#!/usr/bin/env python3
"""Local HTTP server for the cohere-transcribe.blood browser demo.

Zero external Python dependencies (Python 3 stdlib only). Keeps a persistent
`./cohere_transcribe serve <model>` child process alive behind a thread lock
for sub-second transcription latency.

Usage:
    python3 demo/server.py [--model models/cohere-nano-q4.ctb]
                           [--bin ./cohere_transcribe]
                           [--host 127.0.0.1] [--port 8765] [--selftest]
"""

from __future__ import annotations

import argparse
import atexit
import collections
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MODELS_DIR = REPO_ROOT / "models"
SAMPLES_DIR = REPO_ROOT / "tests" / "audio"
SAMPLES_JSON = REPO_ROOT / "tests" / "samples.json"
INDEX_HTML = HERE / "index.html"

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MiB safety cap

LANGUAGES: list[dict[str, str]] = [
    {"code": "auto", "name": "Auto-detect"},
    {"code": "en", "name": "English"},
    {"code": "zh", "name": "Chinese (Mandarin)"},
    {"code": "fr", "name": "French"},
    {"code": "de", "name": "German"},
    {"code": "es", "name": "Spanish"},
    {"code": "it", "name": "Italian"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "nl", "name": "Dutch"},
    {"code": "pl", "name": "Polish"},
    {"code": "ja", "name": "Japanese"},
    {"code": "ko", "name": "Korean"},
    {"code": "ar", "name": "Arabic"},
    {"code": "el", "name": "Greek"},
    {"code": "vi", "name": "Vietnamese"},
]
VALID_LANGS = {item["code"] for item in LANGUAGES}
VALID_MODES = ("verbatim", "clean")

PREFIX_TO_LANG: list[tuple[str, str]] = [
    ("cmn_hans_cn", "zh"),
    ("cmn_", "zh"),
    ("zh_", "zh"),
    ("en_us", "en"),
    ("en_", "en"),
    ("fr_fr", "fr"),
    ("fr_", "fr"),
    ("de_", "de"),
    ("es_", "es"),
    ("it_", "it"),
    ("pt_", "pt"),
    ("nl_", "nl"),
    ("pl_", "pl"),
    ("ja_", "ja"),
    ("ko_", "ko"),
    ("ar_", "ar"),
    ("el_", "el"),
    ("vi_", "vi"),
]


def infer_lang_from_filename(filename: str) -> str:
    low = filename.lower()
    for prefix, code in PREFIX_TO_LANG:
        if low.startswith(prefix):
            return code
    return "auto"


def read_ctb_quant_label(path: Path) -> str:
    """Read quant_mode from CTB1 header (offset 8, u32 LE)."""
    try:
        with path.open("rb") as f:
            hdr = f.read(12)
        if len(hdr) == 12 and hdr[:4] == b"CTB1":
            qmode = int.from_bytes(hdr[8:12], "little")
            if qmode == 0:
                return "FP16"
            if qmode == 1:
                return "Q4_64"
            return f"Q{qmode}"
    except OSError:
        pass
    low = path.name.lower()
    if "q4" in low:
        return "Q4_64"
    if "fp16" in low or "f16" in low:
        return "FP16"
    return "CTB1"


def discover_models(extra_model: Path | None = None) -> list[dict[str, Any]]:
    """Find all .ctb model files in models/ (plus any explicit --model path)."""
    found: dict[str, Path] = {}
    if MODELS_DIR.is_dir():
        for p in sorted(MODELS_DIR.glob("*.ctb")):
            if p.is_file():
                found[p.name] = p.resolve()
    if extra_model is not None and extra_model.is_file():
        resolved = extra_model.resolve()
        if resolved not in found.values():
            found[resolved.name] = resolved

    entries: list[dict[str, Any]] = []
    for name, path in found.items():
        size_bytes = path.stat().st_size
        size_mb = round(size_bytes / (1024 * 1024), 2)
        quant = read_ctb_quant_label(path)
        try:
            rel = str(path.relative_to(REPO_ROOT))
        except ValueError:
            rel = str(path)
        entries.append(
            {
                "name": name,
                "path": rel,
                "abs_path": str(path),
                "quant": quant,
                "size_bytes": size_bytes,
                "size_mb": size_mb,
                "label": f"{quant} · {name} ({size_mb:.1f} MB)",
            }
        )

    # Prefer smaller / quantized Q4 models first for instant startup
    entries.sort(key=lambda e: (0 if e["quant"] == "Q4_64" else 1, e["size_bytes"], e["name"]))
    return entries


def load_samples_metadata() -> dict[str, dict[str, Any]]:
    """Load optional reference metadata from tests/samples.json keyed by wav filename."""
    meta: dict[str, dict[str, Any]] = {}
    if not SAMPLES_JSON.is_file():
        return meta
    try:
        data = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
        for item in data.get("samples", []):
            audio = item.get("audio", "")
            fn = os.path.basename(audio)
            if fn:
                meta[fn] = item
    except (OSError, json.JSONDecodeError):
        pass
    return meta


def wav_duration_seconds(data: bytes) -> tuple[float, dict[str, int]]:
    """Validate WAV header and return (duration_s, {channels, sampwidth, framerate, nframes})."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Request body must be a valid RIFF/WAVE audio file")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV container: {exc}") from exc
    if sr <= 0 or nf <= 0:
        raise ValueError("WAV file contains no audio frames")
    dur = nf / float(sr)
    return dur, {"channels": ch, "sampwidth": sw, "framerate": sr, "nframes": nf}


def list_samples() -> list[dict[str, Any]]:
    """List test WAV files from tests/audio/ with inferred language and duration."""
    if not SAMPLES_DIR.is_dir():
        return []
    meta_by_name = load_samples_metadata()
    out: list[dict[str, Any]] = []
    for p in sorted(SAMPLES_DIR.glob("*.wav")):
        if not p.is_file():
            continue
        meta = meta_by_name.get(p.name, {})
        lang = meta.get("language") or infer_lang_from_filename(p.name)
        duration_s = meta.get("duration_s")
        if duration_s is None:
            try:
                with wave.open(str(p), "rb") as wf:
                    sr = wf.getframerate()
                    duration_s = round(wf.getnframes() / float(sr), 2) if sr else 0.0
            except (wave.Error, OSError):
                duration_s = 0.0
        out.append(
            {
                "name": p.name,
                "lang": lang,
                "duration_s": round(float(duration_s), 2),
                "size_bytes": p.stat().st_size,
                "url": f"/api/samples/{urllib.parse.quote(p.name)}",
            }
        )
    return out


class ServeWorker:
    """Thread-safe manager for a persistent `./cohere_transcribe serve <model>` process."""

    def __init__(self, binary_path: Path, initial_model: Path | None) -> None:
        self.binary_path = binary_path.resolve()
        self.extra_model = initial_model.resolve() if initial_model is not None else None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self.current_model: Path | None = None
        self.last_error: str | None = None

        models = self.available_models()
        if initial_model is not None and initial_model.is_file():
            self.current_model = initial_model.resolve()
        elif models:
            self.current_model = Path(models[0]["abs_path"])

        if self.can_start():
            try:
                self._start_locked()
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)

    def available_models(self) -> list[dict[str, Any]]:
        return discover_models(self.extra_model)

    def can_start(self) -> bool:
        return (
            self.binary_path.is_file()
            and os.access(self.binary_path, os.X_OK)
            and self.current_model is not None
            and self.current_model.is_file()
        )

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for line in pipe:
                self._stderr_lines.append(line.rstrip())
        except Exception:  # noqa: BLE001
            pass

    def _start_locked(self) -> None:
        self._stop_locked()
        if not self.can_start():
            raise RuntimeError(
                f"Engine not ready (binary={self.binary_path}, model={self.current_model})"
            )
        assert self.current_model is not None
        self._stderr_lines.clear()
        self._proc = subprocess.Popen(
            [str(self.binary_path), "serve", str(self.current_model)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(REPO_ROOT),
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._stderr_thread.start()
        self.last_error = None

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def is_ready(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            return self.can_start()

    def info(self) -> dict[str, Any]:
        models = self.available_models()
        public_models = [
            {k: v for k, v in m.items() if k != "abs_path"} for m in models
        ]
        cur_name = self.current_model.name if self.current_model else None
        cur_size_mb = (
            round(self.current_model.stat().st_size / (1024 * 1024), 2)
            if self.current_model and self.current_model.is_file()
            else 0.0
        )
        cur_quant = (
            read_ctb_quant_label(self.current_model)
            if self.current_model and self.current_model.is_file()
            else None
        )
        return {
            "model": cur_name,
            "model_quant": cur_quant,
            "model_size_mb": cur_size_mb,
            "available_models": public_models,
            "languages": LANGUAGES,
            "modes": list(VALID_MODES),
            "ready": self.is_ready(),
            "last_error": self.last_error,
        }

    def switch_model(self, requested: str) -> dict[str, Any]:
        requested = requested.strip()
        if not requested:
            raise ValueError("Model name is required")
        models = self.available_models()
        target: Path | None = None
        for m in models:
            if requested in (m["name"], m["path"]):
                target = Path(m["abs_path"])
                break
        if target is None:
            raise ValueError(f"Unknown model '{requested}'")

        with self._lock:
            self.current_model = target
            self._start_locked()
        return self.info()

    def _send_and_read_locked(self, wav_path: str, lang: str, mode: str) -> tuple[bool, str]:
        if self._proc is None or self._proc.poll() is not None:
            self._start_locked()
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        line_out = f"{wav_path}\t{lang}\t{mode}\n"
        self._proc.stdin.write(line_out)
        self._proc.stdin.flush()

        while True:
            resp = self._proc.stdout.readline()
            if resp == "":
                rc = self._proc.poll()
                tail = " | ".join(list(self._stderr_lines)[-5:])
                raise RuntimeError(
                    f"serve worker exited unexpectedly (code={rc}){': ' + tail if tail else ''}"
                )
            resp = resp.rstrip("\r\n")
            if resp == "ok" or resp.startswith("ok\t"):
                return True, resp[3:] if resp.startswith("ok\t") else ""
            if resp == "err" or resp.startswith("err\t"):
                return False, resp[4:] if resp.startswith("err\t") else "unknown serve error"
            # Ignore any non-protocol banner line emitted before ok/err

    def transcribe(self, wav_path: str, lang: str, mode: str) -> tuple[bool, str, float]:
        with self._lock:
            t0 = time.perf_counter()
            try:
                ok, payload = self._send_and_read_locked(wav_path, lang, mode)
            except (BrokenPipeError, OSError, RuntimeError):
                # Restart persistent worker once and retry
                self._start_locked()
                t0 = time.perf_counter()
                ok, payload = self._send_and_read_locked(wav_path, lang, mode)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ok, payload, elapsed_ms


def make_handler(worker: ServeWorker) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        server_version = "cohere-transcribe-demo/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            if getattr(self.server, "quiet", False):
                return
            if "live=1" in getattr(self, "path", ""):
                return
            sys.stderr.write(f"[demo] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                if not INDEX_HTML.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "index.html missing"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    INDEX_HTML.read_bytes(),
                )
                return

            if path == "/api/info":
                self._send_json(HTTPStatus.OK, worker.info())
                return

            if path == "/api/models":
                info = worker.info()
                self._send_json(
                    HTTPStatus.OK,
                    {"current": info["model"], "models": info["available_models"]},
                )
                return

            if path == "/api/samples":
                self._send_json(HTTPStatus.OK, {"samples": list_samples()})
                return

            if path.startswith("/api/samples/"):
                raw_name = urllib.parse.unquote(path[len("/api/samples/"):])
                if (
                    not raw_name
                    or "/" in raw_name
                    or "\\" in raw_name
                    or ".." in raw_name
                    or raw_name.startswith(".")
                ):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid sample name"})
                    return
                samples_root = SAMPLES_DIR.resolve()
                candidate = (samples_root / raw_name).resolve()
                if (
                    candidate.parent != samples_root
                    or candidate.suffix.lower() != ".wav"
                    or not candidate.is_file()
                ):
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "sample not found"})
                    return
                self._send_bytes(HTTPStatus.OK, "audio/wav", candidate.read_bytes())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"not found: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/api/switch", "/api/model"):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
                    return
                if length <= 0 or length > 65536:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid JSON body size"})
                    return
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    model_req = str(payload.get("model", ""))
                    info = worker.switch_model(model_req)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
                    return
                info["ok"] = True
                self._send_json(HTTPStatus.OK, info)
                return

            if path == "/api/transcribe":
                qs = urllib.parse.parse_qs(parsed.query)
                lang = qs.get("lang", ["auto"])[0].strip().lower()
                mode = qs.get("mode", ["verbatim"])[0].strip().lower()
                if lang not in VALID_LANGS:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": f"unsupported language '{lang}'"},
                    )
                    return
                if mode not in VALID_MODES:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": f"unsupported mode '{mode}'"},
                    )
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
                    return
                if length <= 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "empty audio body"})
                    return
                if length > MAX_UPLOAD_BYTES:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"ok": False, "error": "audio payload exceeds 200 MB limit"},
                    )
                    return

                wav_bytes = self.rfile.read(length)
                try:
                    audio_s, _wav_meta = wav_duration_seconds(wav_bytes)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                tmp_path: str | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        prefix="ctb_demo_", suffix=".wav", delete=False
                    ) as tf:
                        tf.write(wav_bytes)
                        tmp_path = tf.name

                    ok, text_or_err, latency_ms = worker.transcribe(tmp_path, lang, mode)
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": str(exc), "lang": lang, "mode": mode},
                    )
                    return
                finally:
                    if tmp_path is not None:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass

                if not ok:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {
                            "ok": False,
                            "error": text_or_err,
                            "lang": lang,
                            "mode": mode,
                            "audio_s": round(audio_s, 3),
                            "latency_ms": round(latency_ms, 2),
                        },
                    )
                    return

                rtfx = round(audio_s / (latency_ms / 1000.0), 2) if latency_ms > 0 else 0.0
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "text": text_or_err,
                        "lang": lang,
                        "mode": mode,
                        "model": worker.current_model.name if worker.current_model else None,
                        "audio_s": round(audio_s, 3),
                        "latency_ms": round(latency_ms, 2),
                        "rtfx": rtfx,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"not found: {path}"})

    return DemoHandler


def run_selftest(host: str, binary: Path, model: Path | None) -> int:
    worker = ServeWorker(binary, model)
    handler_cls = make_handler(worker)
    server = ThreadingHTTPServer((host, 0), handler_cls)
    server.quiet = True  # type: ignore[attr-defined]
    port = server.server_address[1]
    base = f"http://{host}:{port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200, f"GET / returned {r.status}"
            assert "cohere-transcribe.blood" in html, "GET / missing title"
        print("ok   GET / (index.html served)")

        # 2. GET /api/info
        with urllib.request.urlopen(f"{base}/api/info", timeout=10) as r:
            info = json.loads(r.read().decode("utf-8"))
            assert r.status == 200
            for key in ("model", "model_size_mb", "available_models", "languages", "modes", "ready"):
                assert key in info, f"/api/info missing {key}"
        print(
            f"ok   GET /api/info (model={info['model']}, ready={info['ready']}, "
            f"models={len(info['available_models'])}, langs={len(info['languages'])})"
        )

        # 3. GET /api/samples
        with urllib.request.urlopen(f"{base}/api/samples", timeout=10) as r:
            samples_data = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and isinstance(samples_data.get("samples"), list)
        print(f"ok   GET /api/samples ({len(samples_data['samples'])} clips)")

        # 4. Path traversal guard
        try:
            urllib.request.urlopen(f"{base}/api/samples/..%2F..%2FDESIGN.md", timeout=5)
            raise AssertionError("path traversal unexpectedly returned 200")
        except urllib.error.HTTPError as exc:
            assert exc.code in (400, 404), f"unexpected status {exc.code}"
        print("ok   GET /api/samples traversal blocked")

        # 5. Live POST /api/transcribe when binary, model, and golden WAV exist
        sample_wav = SAMPLES_DIR / "en_us-1671__row_000110.wav"
        if worker.can_start() and sample_wav.is_file():
            wav_bytes = sample_wav.read_bytes()
            req = urllib.request.Request(
                f"{base}/api/transcribe?lang=en&mode=verbatim",
                data=wav_bytes,
                method="POST",
                headers={"Content-Type": "audio/wav"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                res = json.loads(r.read().decode("utf-8"))
                assert r.status == 200, f"transcribe status {r.status}"
                assert res.get("ok") is True, f"transcribe not ok: {res}"
                text = str(res.get("text", "")).strip()
                assert len(text) > 10, f"transcript too short: {text!r}"
                low = text.lower()
                assert "congress" in low and "2005" in low, (
                    f"transcript accuracy check failed: {text!r}"
                )
            print(
                f"ok   POST /api/transcribe ({res['audio_s']}s audio in {res['latency_ms']:.1f} ms, "
                f"{res['rtfx']}x RT): {text}"
            )

            # 6. Simulate progressive live-streaming ticks (2s and 5s slices)
            with wave.open(str(sample_wav), "rb") as wf:
                sr = wf.getframerate()
                raw_pcm = wf.readframes(wf.getnframes())
            live_parts = []
            for sec in (2.0, 5.0):
                slice_pcm = raw_pcm[: int(sec * sr) * 2]
                hdr = struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF", 36 + len(slice_pcm), b"WAVE",
                    b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
                    b"data", len(slice_pcm),
                )
                req_live = urllib.request.Request(
                    f"{base}/api/transcribe?lang=en&mode=verbatim&live=1",
                    data=hdr + slice_pcm,
                    method="POST",
                    headers={"Content-Type": "audio/wav"},
                )
                with urllib.request.urlopen(req_live, timeout=30) as r:
                    assert r.status == 200
                    d_live = json.loads(r.read().decode("utf-8"))
                    assert d_live.get("ok") is True and d_live.get("text", "").strip()
                    live_parts.append(
                        f"{sec:.0f}s->{d_live['latency_ms']:.1f}ms:{d_live['text']!r}"
                    )
            print("ok   POST /api/transcribe?live=1 (" + " | ".join(live_parts) + ")")
        else:
            print(
                f"skip POST /api/transcribe (binary_ok={binary.is_file()}, "
                f"model={worker.current_model}, wav_ok={sample_wav.is_file()})"
            )
        return 0
    finally:
        server.shutdown()
        server.server_close()
        worker.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Local browser demo server for cohere-transcribe.blood")
    ap.add_argument("--model", type=Path, default=None, help="Path to .ctb model file")
    ap.add_argument(
        "--bin",
        dest="binary",
        type=Path,
        default=REPO_ROOT / "cohere_transcribe",
        help="Path to cohere_transcribe binary (default: ./cohere_transcribe)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument("--selftest", action="store_true", help="Run automated self-test and exit")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(args.host, args.binary, args.model)

    worker = ServeWorker(args.binary, args.model)
    atexit.register(worker.close)
    handler_cls = make_handler(worker)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    info = worker.info()
    print(
        f"cohere-transcribe.blood demo listening on http://{args.host}:{args.port} "
        f"(model={info['model']}, ready={info['ready']})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down...", flush=True)
    finally:
        server.server_close()
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
