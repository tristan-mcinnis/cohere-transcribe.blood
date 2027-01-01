#!/usr/bin/env python3
"""End-to-end numerical and multilingual parity checks for cohere-transcribe.blood.

Suites:
  a) stages : stage-by-stage FP32 tensor parity (`gate0_run dump` vs ref_pytorch.py)
  b) fp16   : end-to-end multilingual parity on all tests/audio/*.wav (FP16)
  c) q4     : end-to-end multilingual parity on all tests/audio/*.wav (Q4_64)
  d) cli    : --lang auto, --mode clean, --json, --stats, serve mode, >30s chunking
  e) errors : missing model, missing wav, invalid wav, unknown language code

Usage:
    python3 tests/check_parity.py [--fp16 models/cohere-nano-fp16.ctb]
                                  [--q4 models/cohere-nano-q4.ctb]
                                  [--bin ./cohere_transcribe]
                                  [--gate0 ./gate0_run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
AUDIO_DIR = HERE / "audio"
SAMPLES_JSON = HERE / "samples.json"
REF_SCRIPT = HERE / "ref_pytorch.py"

STAGES = [
    "mel.f32",
    "sub.f32",
    "enc_l0.f32",
    "enc_out.f32",
    "enc_proj.f32",
    "dec_logits0.f32",
]
MIN_COSINE_SIM = 0.999
MAX_Q4_ERR_PCT = 5.0


# ---------------------------------------------------------------------------
# Text normalization & WER/CER helpers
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
    out: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def tokenize_for_error(text: str, lang: str) -> list[str]:
    """Tokenize into words (Latin/etc.) or CJK chars + Latin words (zh/ja)."""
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


def error_rate(ref_text: str, hyp_text: str, lang: str) -> tuple[int, int, float]:
    ref_toks = tokenize_for_error(ref_text, lang)
    hyp_toks = tokenize_for_error(hyp_text, lang)
    edits = edit_distance(ref_toks, hyp_toks)
    denom = max(len(ref_toks), 1)
    return edits, len(ref_toks), 100.0 * edits / denom


def load_golden_samples() -> list[dict[str, Any]]:
    """Return golden sample entries matching WAV files present in tests/audio/."""
    wavs = sorted(AUDIO_DIR.glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No .wav files found in {AUDIO_DIR}")

    by_name: dict[str, dict[str, Any]] = {}
    if SAMPLES_JSON.is_file():
        data = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
        for item in data.get("samples", []):
            fn = os.path.basename(item.get("audio", ""))
            if fn:
                by_name[fn] = item

    out: list[dict[str, Any]] = []
    for wav in wavs:
        meta = by_name.get(wav.name)
        if meta is None:
            raise RuntimeError(f"WAV {wav.name} not found in {SAMPLES_JSON}")
        outputs = meta.get("outputs", {})
        verb = outputs.get("verbatim", {})
        clean = outputs.get("clean", {})
        out.append(
            {
                "name": wav.name,
                "path": wav,
                "lang": meta["language"],
                "duration_s": float(meta.get("duration_s", 0.0)),
                "verbatim_ref": verb.get("nemo_transcript") or verb.get("transcript", ""),
                "verbatim_tf": verb.get("transcript", ""),
                "clean_ref": clean.get("nemo_transcript") or clean.get("transcript", ""),
            }
        )
    return out


def run_cmd(cmd: list[str], timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# (a) Stage-by-stage numerical parity
# ---------------------------------------------------------------------------
def ensure_ref_dump(ref_dir: Path, wav: Path, fp16: Path) -> None:
    if all((ref_dir / name).is_file() for name in STAGES):
        return
    print(f"[stages] generating FP32 reference dump in {ref_dir} via {REF_SCRIPT.name}...")
    ref_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = REPO_ROOT / "models" / "hf"
    cmd = [sys.executable, str(REF_SCRIPT)]
    if hf_dir.is_dir():
        cmd += ["--hf-dir", str(hf_dir)]
    else:
        cmd += ["--ctb", str(fp16)]
    cmd += [
        "--wav",
        str(wav),
        "--lang",
        "en",
        "--mode",
        "verbatim",
        "--dither",
        "0",
        "--dump-dir",
        str(ref_dir),
    ]
    r = run_cmd(cmd, timeout=600.0)
    if r.returncode != 0:
        raise RuntimeError(f"ref_pytorch.py failed (exit {r.returncode}):\n{r.stderr[-800:]}")


def run_gate0_dump(gate0: Path, fp16: Path, wav: Path, out_dir: Path) -> None:
    attempts = [
        [str(gate0), "dump", str(fp16), str(wav), str(out_dir)],
        [str(gate0), "dump", str(fp16), str(wav), str(out_dir), "--lang", "en", "--mode", "verbatim"],
        [str(gate0), "dump", str(fp16), str(wav), "en", "verbatim", str(out_dir)],
    ]
    last_err = ""
    for cmd in attempts:
        r = run_cmd(cmd, timeout=180.0)
        if r.returncode == 0 and (out_dir / "mel.f32").is_file():
            return
        last_err = f"cmd={' '.join(cmd)} exit={r.returncode}\nstdout={r.stdout[-300:]}\nstderr={r.stderr[-400:]}"
    raise RuntimeError(f"gate0_run dump failed:\n{last_err}")


def check_stages(gate0: Path, fp16: Path, ref_dir: Path) -> bool:
    print("\n=== (a) Stage-by-stage numerical parity ===")
    wav = AUDIO_DIR / "en_us-1671__row_000110.wav"
    if not gate0.is_file():
        print(f"FAIL missing gate0 binary: {gate0}")
        return False
    if not fp16.is_file():
        print(f"FAIL missing FP16 model: {fp16}")
        return False

    ensure_ref_dump(ref_dir, wav, fp16)

    ok_all = True
    with tempfile.TemporaryDirectory(prefix="ctb_gate0_") as tmp:
        dump_dir = Path(tmp)
        run_gate0_dump(gate0, fp16, wav, dump_dir)

        print(f"{'Stage':16s} {'Elements':>10s} {'MaxAbs':>11s} {'MeanAbs':>11s} {'CosSim':>10s}  Status")
        for name in STAGES:
            ref_path = ref_dir / name
            got_path = dump_dir / name
            if not got_path.is_file():
                print(f"{name:16s} {'MISSING':>10s} {'-':>11s} {'-':>11s} {'-':>10s}  FAIL")
                ok_all = False
                continue
            ref = np.fromfile(ref_path, dtype="<f4")
            got = np.fromfile(got_path, dtype="<f4")
            if ref.shape != got.shape:
                print(
                    f"{name:16s} shape mismatch got={got.size} ref={ref.size}  FAIL"
                )
                ok_all = False
                continue
            if not np.all(np.isfinite(got)):
                print(f"{name:16s} {got.size:10d} non-finite values detected  FAIL")
                ok_all = False
                continue

            diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            max_abs = float(np.max(diff))
            mean_abs = float(np.mean(diff))
            ref64 = ref.astype(np.float64)
            got64 = got.astype(np.float64)
            denom = float(np.linalg.norm(ref64) * np.linalg.norm(got64))
            cos_sim = float(np.dot(ref64, got64) / denom) if denom > 0 else 1.0
            stage_ok = cos_sim >= MIN_COSINE_SIM

            extra = ""
            if name == "dec_logits0.f32":
                ref_top1 = int(np.argmax(ref))
                got_top1 = int(np.argmax(got))
                top_ok = ref_top1 == got_top1
                stage_ok = stage_ok and top_ok
                extra = f" (top1={got_top1}, ref={ref_top1})"

            status = "PASS" if stage_ok else "FAIL"
            if not stage_ok:
                ok_all = False
            print(
                f"{name:16s} {got.size:10d} {max_abs:11.4e} {mean_abs:11.4e} {cos_sim:10.6f}  {status}{extra}"
            )

    return ok_all


# ---------------------------------------------------------------------------
# (b) & (c) End-to-end multilingual parity (FP16 and Q4_64)
# ---------------------------------------------------------------------------
def check_multilingual(
    label: str,
    binary: Path,
    model: Path,
    samples: list[dict[str, Any]],
    max_err_pct: float,
) -> bool:
    print(f"\n=== End-to-end multilingual parity ({label}) ===")
    if not model.is_file():
        print(f"FAIL missing model: {model}")
        return False

    total_edits = 0
    total_tokens = 0
    ok_all = True

    for s in samples:
        cmd = [
            str(binary),
            "transcribe",
            str(model),
            str(s["path"]),
            "--lang",
            s["lang"],
            "--mode",
            "verbatim",
        ]
        r = run_cmd(cmd, timeout=180.0)
        if r.returncode != 0:
            print(f"FAIL {s['name']} ({s['lang']}): exit {r.returncode}: {r.stderr.strip()}")
            ok_all = False
            continue
        hyp = r.stdout.strip()
        ref = s["verbatim_ref"].strip()
        edits, ntok, rate = error_rate(ref, hyp, s["lang"])
        total_edits += edits
        total_tokens += ntok
        exact = hyp == ref
        metric_name = "CER" if s["lang"] in ("zh", "ja") else "WER"
        tag = "EXACT" if exact else f"{metric_name}={rate:.2f}%"
        print(f"  [{s['lang']}] {s['name']:34s} {tag}")
        if not exact:
            print(f"       ref: {ref}")
            print(f"       hyp: {hyp}")

    agg_rate = 100.0 * total_edits / max(total_tokens, 1)
    passed = ok_all and agg_rate <= max_err_pct
    print(
        f"  -> {label} aggregate error rate: {agg_rate:.2f}% "
        f"({total_edits}/{total_tokens} edits, threshold <= {max_err_pct:.2f}%) -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed


# ---------------------------------------------------------------------------
# (d) CLI feature coverage
# ---------------------------------------------------------------------------
def synthesize_long_wav(dest: Path) -> float:
    """Concatenate en_us-1671 + 3s silence + en_us-1852 + 3s silence + en_us-1671."""
    wav_a = AUDIO_DIR / "en_us-1671__row_000110.wav"
    wav_b = AUDIO_DIR / "en_us-1852__row_000300.wav"
    with wave.open(str(wav_a), "rb") as wf:
        params = wf.getparams()
        pcm_a = wf.readframes(wf.getnframes())
    with wave.open(str(wav_b), "rb") as wf:
        pcm_b = wf.readframes(wf.getnframes())

    sr = params.framerate
    silence_bytes = b"\x00" * (sr * 3 * params.sampwidth * params.nchannels)
    joined = pcm_a + silence_bytes + pcm_b + silence_bytes + pcm_a
    with wave.open(str(dest), "wb") as out:
        out.setparams(params)
        out.writeframes(joined)
    nframes = len(joined) // (params.sampwidth * params.nchannels)
    return nframes / float(sr)


def check_cli_features(binary: Path, model: Path, samples: list[dict[str, Any]]) -> bool:
    print("\n=== (d) CLI feature coverage ===")
    ok_all = True
    by_name = {s["name"]: s for s in samples}
    en1 = by_name["en_us-1671__row_000110.wav"]
    zh1 = by_name["cmn_hans_cn-1972__row_000562.wav"]
    fr1 = by_name["fr_fr-1735__row_000425.wav"]

    def check(cond: bool, msg: str) -> None:
        nonlocal ok_all
        print(f"  {'PASS' if cond else 'FAIL'} {msg}")
        if not cond:
            ok_all = False

    # 1. --lang auto across EN, ZH, FR
    for s in (en1, zh1, fr1):
        r = run_cmd([str(binary), "transcribe", str(model), str(s["path"]), "--lang", "auto"])
        hyp = r.stdout.strip()
        _, _, rate = error_rate(s["verbatim_ref"], hyp, s["lang"])
        check(
            r.returncode == 0 and len(hyp) > 0 and rate <= 15.0,
            f"--lang auto on {s['name']} (exit={r.returncode}, err={rate:.2f}%)",
        )

    # 2. --mode clean
    r = run_cmd(
        [str(binary), "transcribe", str(model), str(en1["path"]), "--lang", "en", "--mode", "clean"]
    )
    hyp_clean = r.stdout.strip()
    _, _, clean_rate = error_rate(en1["clean_ref"], hyp_clean, "en")
    check(
        r.returncode == 0 and len(hyp_clean) > 0 and clean_rate <= 5.0,
        f"--mode clean on {en1['name']} (exit={r.returncode}, wer={clean_rate:.2f}%)",
    )

    # 3. --json
    r = run_cmd(
        [str(binary), "transcribe", str(model), str(en1["path"]), "--lang", "en", "--json"]
    )
    json_ok = False
    json_detail = ""
    if r.returncode == 0:
        try:
            obj = json.loads(r.stdout)
            json_ok = isinstance(obj, dict) and isinstance(obj.get("text"), str) and len(obj["text"].strip()) > 0
            json_detail = f"keys={sorted(obj.keys())}"
        except json.JSONDecodeError as exc:
            json_detail = f"invalid JSON: {exc}"
    else:
        json_detail = f"exit={r.returncode} stderr={r.stderr.strip()}"
    check(json_ok, f"--json output schema ({json_detail})")

    # 4. --stats
    r = run_cmd(
        [str(binary), "transcribe", str(model), str(en1["path"]), "--lang", "en", "--stats"]
    )
    has_stats = bool(r.stderr.strip()) or ("ms" in r.stdout.lower())
    check(
        r.returncode == 0 and bool(r.stdout.strip()) and has_stats,
        f"--stats output (exit={r.returncode}, stderr_len={len(r.stderr.strip())})",
    )

    # 5. Persistent serve mode (multi-request with language & mode switching)
    serve_ok = True
    serve_detail = ""
    proc = subprocess.Popen(
        [str(binary), "serve", str(model)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        reqs = [
            (en1, "en", "verbatim"),
            (zh1, "zh", "verbatim"),
            (fr1, "fr", "verbatim"),
            (en1, "auto", "clean"),
        ]
        for s, req_lang, req_mode in reqs:
            proc.stdin.write(f"{s['path']}\t{req_lang}\t{req_mode}\n")
            proc.stdin.flush()
            resp = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    serve_ok = False
                    serve_detail = f"EOF on {s['name']}"
                    break
                line = line.rstrip("\r\n")
                if line.startswith("ok\t") or line.startswith("err\t"):
                    resp = line
                    break
            if not serve_ok:
                break
            if not resp.startswith("ok\t"):
                serve_ok = False
                serve_detail = f"non-ok response on {s['name']}: {resp}"
                break
            got_text = resp[3:].strip()
            ref_txt = s["clean_ref"] if req_mode == "clean" else s["verbatim_ref"]
            _, _, rate = error_rate(ref_txt, got_text, s["lang"])
            if not got_text or rate > 15.0:
                serve_ok = False
                serve_detail = f"mismatch on {s['name']} ({req_lang}/{req_mode}): err={rate:.2f}%"
                break
        proc.stdin.close()
        rc = proc.wait(timeout=10.0)
        if rc != 0:
            serve_ok = False
            serve_detail = f"non-zero serve exit {rc}"
        elif serve_ok:
            serve_detail = f"{len(reqs)} multi-lang/mode requests ok"
    except Exception as exc:  # noqa: BLE001
        serve_ok = False
        serve_detail = str(exc)
        proc.kill()
        proc.wait()
    check(serve_ok, f"serve persistent mode ({serve_detail})")

    # 6. Long-audio >30s chunking
    with tempfile.TemporaryDirectory(prefix="ctb_long_") as tmp:
        long_wav = Path(tmp) / "long_concat.wav"
        dur_s = synthesize_long_wav(long_wav)
        r = run_cmd(
            [str(binary), "transcribe", str(model), str(long_wav), "--lang", "en", "--mode", "verbatim"],
            timeout=240.0,
        )
        txt = r.stdout.strip()
        low = txt.lower()
        seg1_and_3 = len(re.findall(r"congress", low)) >= 2 and len(re.findall(r"adult pornography", low)) >= 2
        seg2 = ("blogs" in low) and ("analytical" in low) and ("particular issues" in low)
        long_ok = r.returncode == 0 and dur_s > 30.0 and seg1_and_3 and seg2
        check(
            long_ok,
            f"long-audio >30s chunking ({dur_s:.1f}s -> {len(txt)} chars, seg1&3={seg1_and_3}, seg2={seg2})",
        )
        if not long_ok:
            print(f"       output: {txt}")
            if r.stderr.strip():
                print(f"       stderr: {r.stderr.strip()[:300]}")

    return ok_all


# ---------------------------------------------------------------------------
# (e) Error handling
# ---------------------------------------------------------------------------
def check_error_handling(binary: Path, model: Path) -> bool:
    print("\n=== (e) Error handling ===")
    ok_all = True
    wav = AUDIO_DIR / "en_us-1671__row_000110.wav"

    def expect_err(label: str, cmd: list[str]) -> None:
        nonlocal ok_all
        r = run_cmd(cmd, timeout=30.0)
        combined = (r.stderr + "\n" + r.stdout).strip()
        has_msg = "error:" in combined.lower() or "error" in combined.lower()
        passed = r.returncode != 0 and has_msg
        print(
            f"  {'PASS' if passed else 'FAIL'} {label} "
            f"(exit={r.returncode}, msg={combined.splitlines()[0] if combined else '<empty>'})"
        )
        if not passed:
            ok_all = False

    expect_err("missing model", [str(binary), "transcribe", "/tmp/ctb_nonexistent_model.ctb", str(wav)])
    expect_err("missing wav", [str(binary), "transcribe", str(model), "/tmp/ctb_nonexistent_audio.wav"])

    with tempfile.NamedTemporaryFile(prefix="ctb_bad_", suffix=".wav", delete=False) as tf:
        tf.write(b"NOT_A_VALID_RIFF_WAVE_FILE_0123456789")
        bad_wav = tf.name
    try:
        expect_err("invalid wav", [str(binary), "transcribe", str(model), bad_wav])
    finally:
        try:
            os.unlink(bad_wav)
        except OSError:
            pass

    expect_err(
        "unknown language code",
        [str(binary), "transcribe", str(model), str(wav), "--lang", "xx"],
    )

    return ok_all


def main() -> int:
    ap = argparse.ArgumentParser(description="Parity & feature test suite for cohere-transcribe.blood")
    ap.add_argument("--fp16", type=Path, default=REPO_ROOT / "models" / "cohere-nano-fp16.ctb")
    ap.add_argument("--q4", type=Path, default=REPO_ROOT / "models" / "cohere-nano-q4.ctb")
    ap.add_argument("--bin", dest="binary", type=Path, default=REPO_ROOT / "cohere_transcribe")
    ap.add_argument("--gate0", type=Path, default=REPO_ROOT / "gate0_run")
    ap.add_argument("--ref-dir", type=Path, default=Path("/tmp/ref_en1671_fp32"))
    ap.add_argument(
        "--only",
        default="stages,fp16,q4,cli,errors",
        help="Comma-separated subset of suites to run (default: stages,fp16,q4,cli,errors)",
    )
    args = ap.parse_args()

    suites = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    samples = load_golden_samples()

    if not args.binary.is_file() and any(s in suites for s in ("fp16", "q4", "cli", "errors")):
        print(f"FAIL binary not found: {args.binary}", file=sys.stderr)
        return 1

    results: dict[str, bool] = {}

    if "stages" in suites:
        results["stages"] = check_stages(args.gate0, args.fp16, args.ref_dir)
    if "fp16" in suites:
        results["fp16"] = check_multilingual("FP16", args.binary, args.fp16, samples, max_err_pct=0.0)
    if "q4" in suites:
        results["q4"] = check_multilingual("Q4_64", args.binary, args.q4, samples, max_err_pct=MAX_Q4_ERR_PCT)
    if "cli" in suites:
        cli_model = args.fp16 if args.fp16.is_file() else args.q4
        results["cli"] = check_cli_features(args.binary, cli_model, samples)
    if "errors" in suites:
        err_model = args.fp16 if args.fp16.is_file() else args.q4
        results["errors"] = check_error_handling(args.binary, err_model)

    print("\n=== Summary ===")
    failed = 0
    for name, passed in results.items():
        print(f"  {name:10s}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            failed += 1
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
