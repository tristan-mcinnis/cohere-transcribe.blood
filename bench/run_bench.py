#!/usr/bin/env python3
"""Benchmark suite for cohere-transcribe.blood.

Benchmarks:
  - ./cohere_transcribe FP16 cold (`transcribe`)
  - ./cohere_transcribe FP16 warm (`serve`)
  - ./cohere_transcribe Q4_64 cold (`transcribe`)
  - ./cohere_transcribe Q4_64 warm (`serve`)
  - tests/ref_pytorch.py (NumPy CPU FP32 baseline)

Measures wall time, compute ms, RTFx, peak RSS via `/usr/bin/time -l`, binary size,
model size, and WER/CER against `tests/samples.json`.
Prints a Markdown table and saves JSON to `bench/results/latest.json`.

Usage:
    python3 bench/run_bench.py [--quick] [--skip-ref] [--rounds 1]
                               [--bin ./cohere_transcribe]
                               [--fp16 models/cohere-nano-fp16.ctb]
                               [--q4 models/cohere-nano-q4.ctb]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
AUDIO_DIR = REPO_ROOT / "tests" / "audio"
SAMPLES_JSON = REPO_ROOT / "tests" / "samples.json"
REF_SCRIPT = REPO_ROOT / "tests" / "ref_pytorch.py"
RESULTS_DIR = HERE / "results"


# ---------------------------------------------------------------------------
# WER / CER helpers (matching tests/check_parity.py)
# ---------------------------------------------------------------------------
def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x3040 <= cp <= 0x30FF)
        or (0xAC00 <= cp <= 0xD7AF)
    )


def strip_punct(text: str) -> str:
    return "".join(" " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in text)


def tokenize_for_error(text: str, lang: str) -> list[str]:
    cleaned = strip_punct(text).lower()
    if lang in ("zh", "ja"):
        tokens: list[str] = []
        buf: list[str] = []
        for ch in cleaned:
            if ch.isspace():
                if buf:
                    tokens.append("".join(buf))
                    buf = []
            elif is_cjk_char(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
        return tokens
    return cleaned.split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def compute_errors(ref_text: str, hyp_text: str, lang: str) -> tuple[int, int]:
    rt = tokenize_for_error(ref_text, lang)
    ht = tokenize_for_error(hyp_text, lang)
    return edit_distance(rt, ht), len(rt)


# ---------------------------------------------------------------------------
# System metadata & helpers
# ---------------------------------------------------------------------------
def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5.0).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def machine_info() -> dict[str, Any]:
    mem_str = sh(["sysctl", "-n", "hw.memsize"])
    return {
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_gb": round(int(mem_str) / (1024**3), 1) if mem_str.isdigit() else None,
        "macos": sh(["sw_vers", "-productVersion"]),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def load_clips(quick: bool) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    if SAMPLES_JSON.is_file():
        data = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
        for item in data.get("samples", []):
            fn = os.path.basename(item.get("audio", ""))
            if fn:
                by_name[fn] = item

    wavs = sorted(AUDIO_DIR.glob("*.wav"))
    if quick:
        preferred = AUDIO_DIR / "en_us-1671__row_000110.wav"
        wavs = [preferred] if preferred.is_file() else wavs[:1]

    clips: list[dict[str, Any]] = []
    for wav in wavs:
        meta = by_name.get(wav.name, {})
        verb = meta.get("outputs", {}).get("verbatim", {})
        clips.append(
            {
                "name": wav.name,
                "path": wav,
                "lang": meta.get("language", "en"),
                "duration_s": round(wav_duration_s(wav), 3),
                "ref": (verb.get("nemo_transcript") or verb.get("transcript") or "").strip(),
            }
        )
    return clips


def parse_rss_bytes(stderr: str) -> int | None:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)
    return int(m.group(1)) if m else None


def parse_compute_ms(stderr: str, fallback_ms: float) -> float:
    """Parse GPU/compute/infer timing from --stats or ref_pytorch stderr when available."""
    # e.g. infer=1.23s (ref_pytorch.py)
    m = re.search(r"\binfer=([0-9.]+)s\b", stderr)
    if m:
        return float(m.group(1)) * 1000.0
    # e.g. "mel 2.449 ms, encode 55.917 ms, decode 41.826 ms" (--stats)
    m_mel = re.search(r"\bmel\s+([0-9.]+)\s*ms\b", stderr)
    m_enc = re.search(r"\bencode\s+([0-9.]+)\s*ms\b", stderr)
    m_dec = re.search(r"\bdecode\s+([0-9.]+)\s*ms\b", stderr)
    if m_mel and m_enc and m_dec:
        return float(m_mel.group(1)) + float(m_enc.group(1)) + float(m_dec.group(1))
    # Fallback: total 137.693 ms or total=137.693ms
    for pat in (
        r"\b(?:total|compute|infer|gpu)[_ ]?(?:time)?\s*[=:]?\s*([0-9.]+)\s*ms\b",
        r"\b([0-9.]+)\s*ms\s+total\b",
    ):
        m = re.search(pat, stderr, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return fallback_ms


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------
def bench_cold_cli(
    label: str,
    binary: Path,
    model: Path,
    clips: list[dict[str, Any]],
    rounds: int,
) -> dict[str, Any]:
    per_clip_runs: dict[str, list[dict[str, Any]]] = {c["name"]: [] for c in clips}
    peak_rss_list: list[int] = []
    total_edits = 0
    total_tokens = 0

    for rd in range(rounds):
        for c in clips:
            cmd = [
                "/usr/bin/time",
                "-l",
                str(binary),
                "transcribe",
                str(model),
                str(c["path"]),
                "--lang",
                c["lang"],
                "--mode",
                "verbatim",
                "--stats",
            ]
            t0 = time.perf_counter()
            r = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=240.0,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            rss = parse_rss_bytes(r.stderr)
            if rss:
                peak_rss_list.append(rss)
            compute_ms = parse_compute_ms(r.stderr, wall_ms)
            hyp = r.stdout.strip()
            if r.returncode != 0:
                raise RuntimeError(f"{label} failed on {c['name']}: {r.stderr.strip()[-400:]}")
            if rd == 0 and c["ref"]:
                e, n = compute_errors(c["ref"], hyp, c["lang"])
                total_edits += e
                total_tokens += n
            per_clip_runs[c["name"]].append(
                {"wall_ms": wall_ms, "compute_ms": compute_ms, "rss_bytes": rss}
            )

    return summarize_engine(
        label=label,
        model_size_mb=round(model.stat().st_size / (1024 * 1024), 2),
        clips=clips,
        per_clip_runs=per_clip_runs,
        peak_rss_bytes=max(peak_rss_list) if peak_rss_list else None,
        total_edits=total_edits,
        total_tokens=total_tokens,
    )


def bench_warm_serve(
    label: str,
    binary: Path,
    model: Path,
    clips: list[dict[str, Any]],
    rounds: int,
) -> dict[str, Any]:
    per_clip_runs: dict[str, list[dict[str, Any]]] = {c["name"]: [] for c in clips}
    total_edits = 0
    total_tokens = 0

    proc = subprocess.Popen(
        ["/usr/bin/time", "-l", str(binary), "serve", str(model)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        def send_one(clip: dict[str, Any]) -> tuple[str, float]:
            t0 = time.perf_counter()
            proc.stdin.write(f"{clip['path']}\t{clip['lang']}\tverbatim\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"{label} serve exited early on {clip['name']}")
                line = line.rstrip("\r\n")
                if line.startswith("ok\t"):
                    return line[3:].strip(), (time.perf_counter() - t0) * 1000.0
                if line.startswith("err\t"):
                    raise RuntimeError(f"{label} serve error on {clip['name']}: {line[4:]}")

        # Warmup request (not counted) so Metal pipeline caches and weights are hot
        send_one(clips[0])

        for rd in range(rounds):
            for c in clips:
                hyp, req_ms = send_one(c)
                if rd == 0 and c["ref"]:
                    e, n = compute_errors(c["ref"], hyp, c["lang"])
                    total_edits += e
                    total_tokens += n
                per_clip_runs[c["name"]].append({"wall_ms": req_ms, "compute_ms": req_ms})

        proc.stdin.close()
        stderr_out = proc.stderr.read()
        rc = proc.wait(timeout=15.0)
        if rc != 0:
            raise RuntimeError(f"{label} serve exited {rc}: {stderr_out.strip()[-400:]}")
        peak_rss = parse_rss_bytes(stderr_out)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    return summarize_engine(
        label=label,
        model_size_mb=round(model.stat().st_size / (1024 * 1024), 2),
        clips=clips,
        per_clip_runs=per_clip_runs,
        peak_rss_bytes=peak_rss,
        total_edits=total_edits,
        total_tokens=total_tokens,
    )


def bench_ref_numpy(
    fp16: Path,
    clips: list[dict[str, Any]],
    rounds: int,
) -> dict[str, Any]:
    per_clip_runs: dict[str, list[dict[str, Any]]] = {c["name"]: [] for c in clips}
    peak_rss_list: list[int] = []
    total_edits = 0
    total_tokens = 0

    hf_dir = REPO_ROOT / "models" / "hf"
    src_args = ["--ctb", str(fp16)] if fp16.is_file() else ["--hf-dir", str(hf_dir)]
    model_size_mb = (
        round(fp16.stat().st_size / (1024 * 1024), 2)
        if fp16.is_file()
        else round(
            sum(p.stat().st_size for p in hf_dir.glob("*.safetensors")) / (1024 * 1024), 2
        )
    )

    for rd in range(rounds):
        for c in clips:
            cmd = [
                "/usr/bin/time",
                "-l",
                sys.executable,
                str(REF_SCRIPT),
                *src_args,
                str(c["path"]),
                "--lang",
                c["lang"],
                "--mode",
                "verbatim",
                "--dither",
                "0",
            ]
            t0 = time.perf_counter()
            r = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600.0,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            rss = parse_rss_bytes(r.stderr)
            if rss:
                peak_rss_list.append(rss)
            compute_ms = parse_compute_ms(r.stderr, wall_ms)
            hyp = r.stdout.strip()
            if r.returncode != 0:
                raise RuntimeError(f"ref_pytorch.py failed on {c['name']}: {r.stderr.strip()[-400:]}")
            if rd == 0 and c["ref"]:
                e, n = compute_errors(c["ref"], hyp, c["lang"])
                total_edits += e
                total_tokens += n
            per_clip_runs[c["name"]].append(
                {"wall_ms": wall_ms, "compute_ms": compute_ms, "rss_bytes": rss}
            )

    return summarize_engine(
        label="NumPy CPU FP32 (ref)",
        model_size_mb=model_size_mb,
        clips=clips,
        per_clip_runs=per_clip_runs,
        peak_rss_bytes=max(peak_rss_list) if peak_rss_list else None,
        total_edits=total_edits,
        total_tokens=total_tokens,
    )


def summarize_engine(
    label: str,
    model_size_mb: float,
    clips: list[dict[str, Any]],
    per_clip_runs: dict[str, list[dict[str, Any]]],
    peak_rss_bytes: int | None,
    total_edits: int,
    total_tokens: int,
) -> dict[str, Any]:
    clip_summary: list[dict[str, Any]] = []
    total_audio_s = 0.0
    total_wall_ms = 0.0
    total_compute_ms = 0.0

    for c in clips:
        runs = per_clip_runs[c["name"]]
        med_wall = statistics.median(r["wall_ms"] for r in runs)
        med_comp = statistics.median(r["compute_ms"] for r in runs)
        dur = c["duration_s"]
        total_audio_s += dur
        total_wall_ms += med_wall
        total_compute_ms += med_comp
        clip_summary.append(
            {
                "name": c["name"],
                "lang": c["lang"],
                "audio_s": dur,
                "wall_ms": round(med_wall, 2),
                "compute_ms": round(med_comp, 2),
                "rtfx": round(dur / (med_comp / 1000.0), 2) if med_comp > 0 else 0.0,
            }
        )

    rtfx_compute = round(total_audio_s / (total_compute_ms / 1000.0), 2) if total_compute_ms > 0 else 0.0
    rtfx_wall = round(total_audio_s / (total_wall_ms / 1000.0), 2) if total_wall_ms > 0 else 0.0
    err_pct = round(100.0 * total_edits / max(total_tokens, 1), 2)

    return {
        "engine": label,
        "model_size_mb": model_size_mb,
        "total_audio_s": round(total_audio_s, 3),
        "total_wall_ms": round(total_wall_ms, 2),
        "total_compute_ms": round(total_compute_ms, 2),
        "rtfx": rtfx_compute,
        "wall_rtfx": rtfx_wall,
        "peak_rss_mb": round(peak_rss_bytes / (1024 * 1024), 1) if peak_rss_bytes else None,
        "wer_cer_pct": err_pct,
        "edits": total_edits,
        "ref_tokens": total_tokens,
        "clips": clip_summary,
    }


def print_markdown_table(report: dict[str, Any]) -> None:
    m = report["machine"]
    bs = report["binary_size_bytes"]
    print(
        f"\nMachine: {m['cpu']} · {m['memory_gb']} GB RAM · macOS {m['macos']} "
        f"| Binary: {bs:,} bytes ({bs / 1024:.1f} KB)\n"
    )
    print(
        "| Engine | Model (MB) | Audio (s) | Wall (ms) | Compute (ms) | RTFx | Peak RSS (MB) | WER/CER |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["engines"]:
        rss = f"{row['peak_rss_mb']:.1f}" if row["peak_rss_mb"] is not None else "n/a"
        print(
            f"| {row['engine']} | {row['model_size_mb']:.1f} | {row['total_audio_s']:.2f} | "
            f"{row['total_wall_ms']:.1f} | {row['total_compute_ms']:.1f} | {row['rtfx']:.1f}x | "
            f"{rss} | {row['wer_cer_pct']:.2f}% |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark cohere-transcribe.blood vs NumPy FP32 ref")
    ap.add_argument("--quick", action="store_true", help="Run 1 clip (en_us-1671) for fast smoke benchmark")
    ap.add_argument("--skip-ref", action="store_true", help="Skip the NumPy CPU FP32 reference baseline")
    ap.add_argument("--rounds", type=int, default=1, help="Number of timed rounds (default: 1)")
    ap.add_argument("--bin", dest="binary", type=Path, default=REPO_ROOT / "cohere_transcribe")
    ap.add_argument("--fp16", type=Path, default=REPO_ROOT / "models" / "cohere-nano-fp16.ctb")
    ap.add_argument("--q4", type=Path, default=REPO_ROOT / "models" / "cohere-nano-q4.ctb")
    args = ap.parse_args()

    if not args.binary.is_file():
        print(f"error: binary not found: {args.binary}", file=sys.stderr)
        return 1

    clips = load_clips(args.quick)
    if not clips:
        print(f"error: no WAV files found in {AUDIO_DIR}", file=sys.stderr)
        return 1

    engines: list[dict[str, Any]] = []
    if args.fp16.is_file():
        print("[bench] FP16 cold...", flush=True)
        engines.append(bench_cold_cli("Blood+Metal FP16 (cold)", args.binary, args.fp16, clips, args.rounds))
        print("[bench] FP16 warm serve...", flush=True)
        engines.append(bench_warm_serve("Blood+Metal FP16 (warm)", args.binary, args.fp16, clips, args.rounds))
    if args.q4.is_file():
        print("[bench] Q4_64 cold...", flush=True)
        engines.append(bench_cold_cli("Blood+Metal Q4_64 (cold)", args.binary, args.q4, clips, args.rounds))
        print("[bench] Q4_64 warm serve...", flush=True)
        engines.append(bench_warm_serve("Blood+Metal Q4_64 (warm)", args.binary, args.q4, clips, args.rounds))
    if not args.skip_ref and REF_SCRIPT.is_file():
        print("[bench] NumPy CPU FP32 reference...", flush=True)
        engines.append(bench_ref_numpy(args.fp16, clips, 1))

    report: dict[str, Any] = {
        "mode": "quick" if args.quick else "full",
        "rounds": args.rounds,
        "machine": machine_info(),
        "binary_size_bytes": args.binary.stat().st_size,
        "model_sizes_bytes": {
            "fp16": args.fp16.stat().st_size if args.fp16.is_file() else None,
            "q4": args.q4.stat().st_size if args.q4.is_file() else None,
        },
        "clips": [{"name": c["name"], "lang": c["lang"], "duration_s": c["duration_s"]} for c in clips],
        "engines": engines,
    }

    print_markdown_table(report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = RESULTS_DIR / "latest.json"
    latest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark results to {latest_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
