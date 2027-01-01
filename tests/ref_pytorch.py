#!/usr/bin/env python3
"""Exact FP32 reference inference for CohereLabs/cohere-transcribe-2.0-nano.

Pure Python 3 + NumPy (works without PyTorch). Loads either:
  - HuggingFace safetensors (`--hf-dir models/hf`), or
  - Converted CTB1 file (`--ctb models/cohere-nano-fp16.ctb`).

Can dump intermediate tensors (`--dump-dir DIR`) for layer-by-layer parity checks
against the Blood + Metal implementation:
  - mel.f32         [T_stft, 128]
  - sub.f32         [T_enc, 768]
  - enc_l0.f32      [T_enc, 768]
  - enc_out.f32     [T_enc, 768]
  - enc_proj.f32    [T_enc, 1024]
  - dec_logits0.f32 [16384]
  - tokens.json     metadata, shapes, prompt_ids, generated_ids, text
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np

# Allow importing helpers from tools/convert.py
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
from convert import (  # noqa: E402
    BATCH_NORM_EPS,
    DEC_HEAD_DIM,
    DEC_HEADS,
    DEC_KV_HEADS,
    DEC_LAYERS,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_Q4_64,
    ENC_HEAD_DIM,
    ENC_HEADS,
    ENC_LAYERS,
    RMS_NORM_EPS,
    ROPE_THETA,
    VOCAB_SIZE,
    SafetensorsReader,
    compute_slaney_mel_fb,
    compute_symmetric_hann,
    dequantize_q4_64,
    fold_conv_batchnorm_fp64,
)

LANG_IDS = {
    "auto": 21,
    "ar": 28,
    "zh": 50,
    "nl": 60,
    "en": 62,
    "fr": 69,
    "de": 76,
    "el": 77,
    "it": 97,
    "ja": 98,
    "ko": 110,
    "pl": 148,
    "pt": 149,
    "es": 169,
    "vi": 194,
}
MODE_IDS = {"verbatim": 221, "clean": 222}
EOS_ID = 3
LOG_ZERO_GUARD = 2.0**-24
MEL_EPS = 1e-5


# ---------------------------------------------------------------------------
# WAV Loading & Long-Audio Chunking (DESIGN.md section 4)
# ---------------------------------------------------------------------------
def load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {sr} Hz: {path}")
    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def split_audio_chunks(waveform: np.ndarray) -> list[np.ndarray]:
    """Split audio > 30s (480,000 samples) at quietest 100ms window in [idx+480k, idx+560k)."""
    total = waveform.shape[0]
    if total <= 480_000:
        return [waveform]
    chunk_size = 560_000  # 35s
    boundary_ctx = 80_000  # 5s
    win_len = 1600  # 100ms
    chunks: list[np.ndarray] = []
    idx = 0
    while idx < total:
        if idx + chunk_size >= total:
            chunks.append(waveform[idx:total])
            break
        search_start = max(idx, idx + chunk_size - boundary_ctx)
        search_end = min(idx + chunk_size, total)
        seg = waveform[search_start:search_end]
        if seg.shape[0] <= win_len:
            split_pt = (search_start + search_end) // 2
        else:
            min_e = float("inf")
            best = search_start
            for i in range(0, seg.shape[0] - win_len, win_len):
                w = seg[i : i + win_len]
                e = float(np.sqrt(np.mean(w * w)))
                if e < min_e:
                    min_e = e
                    best = search_start + i
            split_pt = best
        split_pt = max(idx + 1, min(split_pt, total))
        chunks.append(waveform[idx:split_pt])
        idx = split_pt
    return chunks


# ---------------------------------------------------------------------------
# Weight Loading (HF Safetensors OR CTB1)
# ---------------------------------------------------------------------------
def load_weights_from_hf(hf_dir: Path) -> tuple[dict[str, np.ndarray], list[bytes]]:
    st_path = hf_dir / "model.safetensors"
    tok_path = hf_dir / "tokenizer.json"

    with open(tok_path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    vocab_map = tok["model"]["vocab"]
    inv = [""] * VOCAB_SIZE
    for piece, tid in vocab_map.items():
        inv[tid] = piece
    vocab_pieces: list[bytes] = []
    for tid in range(VOCAB_SIZE):
        if tid <= 254:
            vocab_pieces.append(b"")
        elif tid <= 510:
            vocab_pieces.append(bytes([tid - 255]))
        else:
            vocab_pieces.append(inv[tid].replace("\u2581", " ").encode("utf-8"))

    w: dict[str, np.ndarray] = {}
    with SafetensorsReader(st_path) as r:
        w["audio.mel_fb"] = compute_slaney_mel_fb()
        w["audio.hann"] = compute_symmetric_hann()

        w["pre.c0.w"] = r.get_f32("encoder.pre_encode.conv.0.weight")
        w["pre.c0.b"] = r.get_f32("encoder.pre_encode.conv.0.bias")
        w["pre.c2.w"] = r.get_f32("encoder.pre_encode.conv.2.weight").reshape(256, 3, 3)
        w["pre.c2.b"] = r.get_f32("encoder.pre_encode.conv.2.bias")
        w["pre.c3.w"] = r.get_f32("encoder.pre_encode.conv.3.weight").reshape(256, 256)
        w["pre.c3.b"] = r.get_f32("encoder.pre_encode.conv.3.bias")
        w["pre.c5.w"] = r.get_f32("encoder.pre_encode.conv.5.weight").reshape(256, 3, 3)
        w["pre.c5.b"] = r.get_f32("encoder.pre_encode.conv.5.bias")
        w["pre.c6.w"] = r.get_f32("encoder.pre_encode.conv.6.weight").reshape(256, 256)
        w["pre.c6.b"] = r.get_f32("encoder.pre_encode.conv.6.bias")
        w["pre.out.w"] = r.get_f32("encoder.pre_encode.out.weight")
        w["pre.out.b"] = r.get_f32("encoder.pre_encode.out.bias")

        for i in range(ENC_LAYERS):
            p = f"encoder.layers.{i}"
            w[f"e.{i}.n1"] = r.get_f32(f"{p}.norm_feed_forward1.weight")
            w[f"e.{i}.f1g.w"] = r.get_f32(f"{p}.feed_forward1.gate_proj.weight")
            w[f"e.{i}.f1g.b"] = r.get_f32(f"{p}.feed_forward1.gate_proj.bias")
            w[f"e.{i}.f1u.w"] = r.get_f32(f"{p}.feed_forward1.up_proj.weight")
            w[f"e.{i}.f1u.b"] = r.get_f32(f"{p}.feed_forward1.up_proj.bias")
            w[f"e.{i}.f1d.w"] = r.get_f32(f"{p}.feed_forward1.down_proj.weight")
            w[f"e.{i}.f1d.b"] = r.get_f32(f"{p}.feed_forward1.down_proj.bias")

            w[f"e.{i}.na"] = r.get_f32(f"{p}.norm_self_att.weight")
            w[f"e.{i}.q.w"] = r.get_f32(f"{p}.self_attn.linear_q.weight")
            w[f"e.{i}.k.w"] = r.get_f32(f"{p}.self_attn.linear_k.weight")
            w[f"e.{i}.v.w"] = r.get_f32(f"{p}.self_attn.linear_v.weight")
            w[f"e.{i}.qn"] = r.get_f32(f"{p}.self_attn.q_norm.weight")
            w[f"e.{i}.kn"] = r.get_f32(f"{p}.self_attn.k_norm.weight")
            w[f"e.{i}.o.w"] = r.get_f32(f"{p}.self_attn.linear_out.weight")
            w[f"e.{i}.o.b"] = r.get_f32(f"{p}.self_attn.linear_out.bias")

            w[f"e.{i}.nc"] = r.get_f32(f"{p}.norm_conv.weight")
            w[f"e.{i}.pw1.w"] = r.get_f32(f"{p}.conv.pointwise_conv1.weight").reshape(1536, 768)
            w[f"e.{i}.pw1.b"] = r.get_f32(f"{p}.conv.pointwise_conv1.bias")

            dw_w, dw_b = fold_conv_batchnorm_fp64(
                r.get_f32(f"{p}.conv.depthwise_conv.weight"),
                r.get_f32(f"{p}.conv.depthwise_conv.bias"),
                r.get_f32(f"{p}.conv.batch_norm.weight"),
                r.get_f32(f"{p}.conv.batch_norm.bias"),
                r.get_f32(f"{p}.conv.batch_norm.running_mean"),
                r.get_f32(f"{p}.conv.batch_norm.running_var"),
                eps=BATCH_NORM_EPS,
            )
            w[f"e.{i}.dw.w"] = dw_w
            w[f"e.{i}.dw.b"] = dw_b

            w[f"e.{i}.pw2.w"] = r.get_f32(f"{p}.conv.pointwise_conv2.weight").reshape(768, 768)
            w[f"e.{i}.pw2.b"] = r.get_f32(f"{p}.conv.pointwise_conv2.bias")

            w[f"e.{i}.n2"] = r.get_f32(f"{p}.norm_feed_forward2.weight")
            w[f"e.{i}.f2g.w"] = r.get_f32(f"{p}.feed_forward2.gate_proj.weight")
            w[f"e.{i}.f2g.b"] = r.get_f32(f"{p}.feed_forward2.gate_proj.bias")
            w[f"e.{i}.f2u.w"] = r.get_f32(f"{p}.feed_forward2.up_proj.weight")
            w[f"e.{i}.f2u.b"] = r.get_f32(f"{p}.feed_forward2.up_proj.bias")
            w[f"e.{i}.f2d.w"] = r.get_f32(f"{p}.feed_forward2.down_proj.weight")
            w[f"e.{i}.f2d.b"] = r.get_f32(f"{p}.feed_forward2.down_proj.bias")

        w["e.fn"] = r.get_f32("encoder.final_norm.weight")
        w["proj.w"] = r.get_f32("transf_decoder._decoder.encoder_bridge.weight")
        w["d.emb"] = r.get_f32("transf_decoder._decoder.embedding.token_embedding.weight")

        for i in range(DEC_LAYERS):
            p = f"transf_decoder._decoder.layers.{i}"
            w[f"d.{i}.ns"] = r.get_f32(f"{p}.self_norm.weight")
            w[f"d.{i}.sq.w"] = r.get_f32(f"{p}.self_attention.q_proj.weight")
            w[f"d.{i}.sk.w"] = r.get_f32(f"{p}.self_attention.k_proj.weight")
            w[f"d.{i}.sv.w"] = r.get_f32(f"{p}.self_attention.v_proj.weight")
            w[f"d.{i}.sqn"] = r.get_f32(f"{p}.self_attention.q_norm.weight")
            w[f"d.{i}.skn"] = r.get_f32(f"{p}.self_attention.k_norm.weight")
            w[f"d.{i}.so.w"] = r.get_f32(f"{p}.self_attention.o_proj.weight")

            w[f"d.{i}.nc"] = r.get_f32(f"{p}.cross_norm.weight")
            w[f"d.{i}.cq.w"] = r.get_f32(f"{p}.cross_attention.q_proj.weight")
            w[f"d.{i}.ck.w"] = r.get_f32(f"{p}.cross_attention.k_proj.weight")
            w[f"d.{i}.cv.w"] = r.get_f32(f"{p}.cross_attention.v_proj.weight")
            w[f"d.{i}.cqn"] = r.get_f32(f"{p}.cross_attention.q_norm.weight")
            w[f"d.{i}.ckn"] = r.get_f32(f"{p}.cross_attention.k_norm.weight")
            w[f"d.{i}.co.w"] = r.get_f32(f"{p}.cross_attention.o_proj.weight")

            w[f"d.{i}.nf"] = r.get_f32(f"{p}.ffn_norm.weight")
            w[f"d.{i}.fg.w"] = r.get_f32(f"{p}.ffn.gate_proj.weight")
            w[f"d.{i}.fu.w"] = r.get_f32(f"{p}.ffn.up_proj.weight")
            w[f"d.{i}.fd.w"] = r.get_f32(f"{p}.ffn.down_proj.weight")

        w["d.fn"] = r.get_f32("transf_decoder._decoder.final_norm.weight")

    return w, vocab_pieces


def load_weights_from_ctb(ctb_path: Path) -> tuple[dict[str, np.ndarray], list[bytes]]:
    with open(ctb_path, "rb") as f:
        hdr = f.read(96)
        fields = struct.unpack("<4s21IQ", hdr)
        assert fields[0] == b"CTB1", f"Bad magic {fields[0]!r}"
        n_tensors, vocab_bytes_len, dir_off = fields[20], fields[21], fields[22]

        vocab_raw = f.read(vocab_bytes_len)
        vocab_pieces: list[bytes] = []
        vp = 0
        for _ in range(VOCAB_SIZE):
            tlen = struct.unpack_from("<H", vocab_raw, vp)[0]
            vp += 2
            vocab_pieces.append(vocab_raw[vp : vp + tlen])
            vp += tlen

        f.seek(dir_off)
        dir_raw = f.read(n_tensors * 88)
        w: dict[str, np.ndarray] = {}
        for idx in range(n_tensors):
            rec = dir_raw[idx * 88 : (idx + 1) * 88]
            name_raw, dtype, ndims, d0, d1, d2, d3, doff, dbytes = struct.unpack("<48s6I2Q", rec)
            name = name_raw.split(b"\x00", 1)[0].decode("ascii")
            shape = tuple((d0, d1, d2, d3)[:ndims])
            f.seek(doff)
            raw = f.read(dbytes)
            if dtype == DTYPE_F32:
                arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
            elif dtype == DTYPE_F16:
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
            elif dtype == DTYPE_Q4_64:
                arr = dequantize_q4_64(raw, shape)
            else:
                raise ValueError(f"Unknown dtype {dtype} for {name}")
            w[name] = arr
    return w, vocab_pieces


# ---------------------------------------------------------------------------
# Math Primitives (exact FP32 matching CohereAsrV2)
# ---------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x, -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x * sigmoid(x)).astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_NORM_EPS) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps) * weight).astype(np.float32)


def rope_cos_sin(seq_len: int, head_dim: int, theta: float = ROPE_THETA) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(seq_len, dtype=np.float64)
    freqs = pos[:, None] * inv_freq[None, :]  # [seq_len, head_dim // 2]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def apply_rope_half(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Half-split RoPE on x [..., head_dim] with cos/sin broadcastable to [..., head_dim // 2]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature Extraction (exact CohereAsrFeatureExtractor)
# ---------------------------------------------------------------------------
def extract_mel(
    audio: np.ndarray,
    mel_fb: np.ndarray,
    hann: np.ndarray,
    dither: float = 0.0,
) -> np.ndarray:
    """Compute normalized log-mel spectrogram [T_stft, 128] F32."""
    x = audio.astype(np.float32, copy=True)
    if dither > 0.0:
        rng = np.random.default_rng(len(x))
        x += dither * rng.standard_normal(len(x)).astype(np.float32)

    # Preemphasis 0.97
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - 0.97 * x[:-1]

    # STFT: n_fft=512, hop=160, win=400, center=True, pad_mode="constant"
    n_fft = 512
    hop = 160
    pad = n_fft // 2  # 256
    t_valid = len(x) // hop  # features_lengths = (L + 512 - 512) // 160
    y_pad = np.pad(y, (pad, pad), mode="constant", constant_values=0.0)

    # Centered 400-sample Hann window in 512-sample frame
    win512 = np.zeros(n_fft, dtype=np.float32)
    win_off = (n_fft - len(hann)) // 2  # 56
    win512[win_off : win_off + len(hann)] = hann

    # Gather frames via stride_tricks [t_valid, 512]
    stride = y_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y_pad, shape=(t_valid, n_fft), strides=(hop * stride, stride)
    )
    windowed = frames * win512[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=-1)  # [t_valid, 257] complex
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2).astype(np.float32)

    mel = power @ mel_fb.T  # [t_valid, 128]
    mel = np.log(mel + LOG_ZERO_GUARD).astype(np.float32)

    # Per-feature normalization with Bessel's correction (N - 1)
    mean = np.mean(mel, axis=0, keepdims=True)
    var = np.sum((mel - mean) ** 2, axis=0, keepdims=True) / max(1, t_valid - 1)
    std = np.sqrt(var)
    mel = ((mel - mean) / (std + MEL_EPS)).astype(np.float32)
    return np.ascontiguousarray(mel, dtype=np.float32)


# ---------------------------------------------------------------------------
# Subsampler Conv2D
# ---------------------------------------------------------------------------
def conv2d_k3_s2_p1(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Standard Conv2d(C_in, C_out, k=3, s=2, p=1) on x [C_in, H, W]."""
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    h_out = (h + 2 - 3) // 2 + 1
    w_out = (w + 2 - 3) // 2 + 1
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    # Extract 3x3 patches at stride 2: [C_in, 3, 3, h_out, w_out]
    patches = np.empty((c_in, 3, 3, h_out, w_out), dtype=np.float32)
    for kh in range(3):
        for kw in range(3):
            patches[:, kh, kw, :, :] = xp[:, kh : kh + 2 * h_out : 2, kw : kw + 2 * w_out : 2]
    col = patches.reshape(c_in * 9, h_out * w_out)
    w_mat = weight.reshape(c_out, c_in * 9)
    out = (w_mat @ col).reshape(c_out, h_out, w_out) + bias[:, None, None]
    return out.astype(np.float32)


def depthwise_conv2d_k3_s2_p1(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Depthwise Conv2d(C, C, k=3, s=2, p=1, groups=C) on x [C, H, W], weight [C, 3, 3]."""
    c, h, w = x.shape
    h_out = (h + 2 - 3) // 2 + 1
    w_out = (w + 2 - 3) // 2 + 1
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    out = np.broadcast_to(bias[:, None, None], (c, h_out, w_out)).copy()
    for kh in range(3):
        for kw in range(3):
            out += weight[:, kh, kw][:, None, None] * xp[:, kh : kh + 2 * h_out : 2, kw : kw + 2 * w_out : 2]
    return out.astype(np.float32)


def pointwise_conv2d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """1x1 Conv2d(C_in, C_out) on x [C_in, H, W], weight [C_out, C_in]."""
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    out = (weight @ x.reshape(c_in, h * w)).reshape(c_out, h, w) + bias[:, None, None]
    return out.astype(np.float32)


def run_subsampler(mel: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    x = mel[None, :, :]  # [1, T_stft, 128]
    x = silu(conv2d_k3_s2_p1(x, w["pre.c0.w"], w["pre.c0.b"]))
    x = depthwise_conv2d_k3_s2_p1(x, w["pre.c2.w"], w["pre.c2.b"])
    x = silu(pointwise_conv2d(x, w["pre.c3.w"], w["pre.c3.b"]))
    x = depthwise_conv2d_k3_s2_p1(x, w["pre.c5.w"], w["pre.c5.b"])
    x = silu(pointwise_conv2d(x, w["pre.c6.w"], w["pre.c6.b"]))
    # [256, T_enc, 16] -> transpose(1, 0, 2) -> [T_enc, 256, 16] -> [T_enc, 4096]
    t_enc = x.shape[1]
    x = np.transpose(x, (1, 0, 2)).reshape(t_enc, 4096)
    x = (x @ w["pre.out.w"].T + w["pre.out.b"]).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# FastConformer Encoder
# ---------------------------------------------------------------------------
def depthwise_conv1d_k9_p4(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Depthwise Conv1d(C, C, k=9, p=4) on x [T, C], weight [C, 9], bias [C]."""
    t_len, c = x.shape
    xp = np.pad(x, ((4, 4), (0, 0)), mode="constant")
    out = np.broadcast_to(bias[None, :], (t_len, c)).copy()
    for k in range(9):
        out += xp[k : k + t_len, :] * weight[:, k][None, :]
    return out.astype(np.float32)


def run_encoder(
    sub: np.ndarray, w: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run 24 Conformer layers + final norm + projector.

    Returns (enc_l0, enc_out, enc_proj).
    """
    t_enc = sub.shape[0]
    cos, sin = rope_cos_sin(t_enc, ENC_HEAD_DIM, ROPE_THETA)
    cos = cos[:, None, :]  # [T, 1, 48]
    sin = sin[:, None, :]
    scale = 1.0 / math.sqrt(ENC_HEAD_DIM)

    x = sub.copy()
    enc_l0 = None

    for i in range(ENC_LAYERS):
        # 1. FFN1 (0.5 residual)
        h = rms_norm(x, w[f"e.{i}.n1"])
        g = silu(h @ w[f"e.{i}.f1g.w"].T + w[f"e.{i}.f1g.b"])
        u = h @ w[f"e.{i}.f1u.w"].T + w[f"e.{i}.f1u.b"]
        ff1 = (g * u) @ w[f"e.{i}.f1d.w"].T + w[f"e.{i}.f1d.b"]
        x = x + 0.5 * ff1

        # 2. Bidirectional Self-Attention with QK-RMSNorm + RoPE
        h = rms_norm(x, w[f"e.{i}.na"])
        q = (h @ w[f"e.{i}.q.w"].T).reshape(t_enc, ENC_HEADS, ENC_HEAD_DIM)
        k = (h @ w[f"e.{i}.k.w"].T).reshape(t_enc, ENC_HEADS, ENC_HEAD_DIM)
        v = (h @ w[f"e.{i}.v.w"].T).reshape(t_enc, ENC_HEADS, ENC_HEAD_DIM)
        q = apply_rope_half(rms_norm(q, w[f"e.{i}.qn"]), cos, sin)
        k = apply_rope_half(rms_norm(k, w[f"e.{i}.kn"]), cos, sin)

        # [H, T, D]
        qh = np.transpose(q, (1, 0, 2))
        kh = np.transpose(k, (1, 0, 2))
        vh = np.transpose(v, (1, 0, 2))
        scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * scale
        probs = softmax(scores, axis=-1)
        attn = np.matmul(probs, vh)  # [H, T, D]
        attn = np.transpose(attn, (1, 0, 2)).reshape(t_enc, 768)
        x = x + (attn @ w[f"e.{i}.o.w"].T + w[f"e.{i}.o.b"])

        # 3. Conv module (PW1 -> GLU -> DW+BN -> SiLU -> PW2)
        h = rms_norm(x, w[f"e.{i}.nc"])
        pw1 = h @ w[f"e.{i}.pw1.w"].T + w[f"e.{i}.pw1.b"]
        glu = pw1[:, :768] * sigmoid(pw1[:, 768:])
        dw = depthwise_conv1d_k9_p4(glu, w[f"e.{i}.dw.w"], w[f"e.{i}.dw.b"])
        pw2 = silu(dw) @ w[f"e.{i}.pw2.w"].T + w[f"e.{i}.pw2.b"]
        x = x + pw2

        # 4. FFN2 (0.5 residual)
        h = rms_norm(x, w[f"e.{i}.n2"])
        g = silu(h @ w[f"e.{i}.f2g.w"].T + w[f"e.{i}.f2g.b"])
        u = h @ w[f"e.{i}.f2u.w"].T + w[f"e.{i}.f2u.b"]
        ff2 = (g * u) @ w[f"e.{i}.f2d.w"].T + w[f"e.{i}.f2d.b"]
        x = x + 0.5 * ff2

        if i == 0:
            enc_l0 = x.copy()

    enc_out = rms_norm(x, w["e.fn"])
    enc_proj = (enc_out @ w["proj.w"].T).astype(np.float32)
    return enc_l0, enc_out, enc_proj


# ---------------------------------------------------------------------------
# Transformer Decoder (4 layers, GQA self-attn + MHA cross-attn, KV cache)
# ---------------------------------------------------------------------------
def run_decoder_greedy(
    enc_proj: np.ndarray,
    w: dict[str, np.ndarray],
    prompt_ids: list[int],
    max_length: int = 512,
) -> tuple[list[int], np.ndarray]:
    """Autoregressive greedy decode. Returns (generated_ids_without_prompt_or_eos, logits0)."""
    t_enc = enc_proj.shape[0]
    scale = 1.0 / math.sqrt(DEC_HEAD_DIM)
    cos_all, sin_all = rope_cos_sin(max_length, DEC_HEAD_DIM, ROPE_THETA)

    # Precompute cross-attention K (with QK-norm, NO RoPE) and V for all 4 layers: [H, T_enc, 128]
    cross_k = []
    cross_v = []
    for l in range(DEC_LAYERS):
        ck = (enc_proj @ w[f"d.{l}.ck.w"].T).reshape(t_enc, DEC_HEADS, DEC_HEAD_DIM)
        ck = rms_norm(ck, w[f"d.{l}.ckn"])
        cv = (enc_proj @ w[f"d.{l}.cv.w"].T).reshape(t_enc, DEC_HEADS, DEC_HEAD_DIM)
        cross_k.append(np.transpose(ck, (1, 0, 2)))
        cross_v.append(np.transpose(cv, (1, 0, 2)))

    # Self-attention KV caches: [layer][kv_head, max_length, 128]
    self_k = [np.zeros((DEC_KV_HEADS, max_length, DEC_HEAD_DIM), dtype=np.float32) for _ in range(DEC_LAYERS)]
    self_v = [np.zeros((DEC_KV_HEADS, max_length, DEC_HEAD_DIM), dtype=np.float32) for _ in range(DEC_LAYERS)]

    emb = w["d.emb"]  # [16384, 1024]
    kv_group = DEC_HEADS // DEC_KV_HEADS  # 2

    def step(tok_id: int, pos: int, need_logits: bool) -> np.ndarray | None:
        x = emb[tok_id].copy()  # [1024]
        cos_p = cos_all[pos]  # [64]
        sin_p = sin_all[pos]

        for l in range(DEC_LAYERS):
            # 1. Causal GQA Self-Attention
            h = rms_norm(x, w[f"d.{l}.ns"])
            sq = (w[f"d.{l}.sq.w"] @ h).reshape(DEC_HEADS, DEC_HEAD_DIM)
            sk = (w[f"d.{l}.sk.w"] @ h).reshape(DEC_KV_HEADS, DEC_HEAD_DIM)
            sv = (w[f"d.{l}.sv.w"] @ h).reshape(DEC_KV_HEADS, DEC_HEAD_DIM)

            sq = apply_rope_half(rms_norm(sq, w[f"d.{l}.sqn"]), cos_p[None, :], sin_p[None, :])
            sk = apply_rope_half(rms_norm(sk, w[f"d.{l}.skn"]), cos_p[None, :], sin_p[None, :])

            self_k[l][:, pos, :] = sk
            self_v[l][:, pos, :] = sv

            k_cur = np.repeat(self_k[l][:, : pos + 1, :], kv_group, axis=0)  # [8, pos+1, 128]
            v_cur = np.repeat(self_v[l][:, : pos + 1, :], kv_group, axis=0)
            scores = np.einsum("hd,htd->ht", sq, k_cur) * scale
            probs = softmax(scores, axis=-1)
            sa = np.einsum("ht,htd->hd", probs, v_cur).reshape(1024)
            x = x + (w[f"d.{l}.so.w"] @ sa)

            # 2. Cross-Attention (MHA, QK-norm, NO RoPE)
            h = rms_norm(x, w[f"d.{l}.nc"])
            cq = (w[f"d.{l}.cq.w"] @ h).reshape(DEC_HEADS, DEC_HEAD_DIM)
            cq = rms_norm(cq, w[f"d.{l}.cqn"])
            scores = np.einsum("hd,htd->ht", cq, cross_k[l]) * scale
            probs = softmax(scores, axis=-1)
            ca = np.einsum("ht,htd->hd", probs, cross_v[l]).reshape(1024)
            x = x + (w[f"d.{l}.co.w"] @ ca)

            # 3. SwiGLU FFN
            h = rms_norm(x, w[f"d.{l}.nf"])
            g = silu(w[f"d.{l}.fg.w"] @ h)
            u = w[f"d.{l}.fu.w"] @ h
            x = x + (w[f"d.{l}.fd.w"] @ (g * u))

        if not need_logits:
            return None
        x = rms_norm(x, w["d.fn"])
        return (emb @ x).astype(np.float32)

    # Prefill prompt tokens 0..len(prompt)-1
    logits0 = None
    for pos, tid in enumerate(prompt_ids):
        logits0 = step(tid, pos, need_logits=(pos == len(prompt_ids) - 1))
    assert logits0 is not None

    generated: list[int] = []
    next_tok = int(np.argmax(logits0))
    pos = len(prompt_ids)
    while next_tok != EOS_ID and pos < max_length:
        generated.append(next_tok)
        logits = step(next_tok, pos, need_logits=True)
        assert logits is not None
        next_tok = int(np.argmax(logits))
        pos += 1

    return generated, logits0


def decode_tokens(token_ids: list[int], vocab_pieces: list[bytes]) -> str:
    raw = b"".join(vocab_pieces[t] for t in token_ids if 0 <= t < len(vocab_pieces))
    return raw.decode("utf-8", errors="replace").strip()


def is_cjk_join(lang: str, texts: list[str]) -> bool:
    if lang in ("zh", "ja"):
        return True
    if lang == "auto":
        joined = "".join(texts)
        cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
        non_ws = sum(1 for ch in joined if not ch.isspace())
        return non_ws > 0 and (cjk * 2 >= non_ws)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="FP32 reference inference for Cohere Transcribe 2.0 Nano")
    ap.add_argument("wav", type=Path, help="Input 16 kHz mono WAV file")
    ap.add_argument("--hf-dir", type=Path, default=REPO_ROOT / "models" / "hf", help="HF weights directory")
    ap.add_argument("--ctb", type=Path, default=None, help="Load weights from a .ctb file instead of HF")
    ap.add_argument("--lang", choices=sorted(LANG_IDS.keys()), default="en", help="Language code (default: en)")
    ap.add_argument("--mode", choices=sorted(MODE_IDS.keys()), default="verbatim", help="Transcript mode")
    ap.add_argument("--dither", type=float, default=0.0, help="Audio dither std (default: 0.0)")
    ap.add_argument("--max-length", type=int, default=512, help="Max total decoder tokens (default: 512)")
    ap.add_argument("--dump-dir", type=Path, default=None, help="Directory to dump .f32 intermediates & tokens.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.ctb is not None:
        w, vocab_pieces = load_weights_from_ctb(args.ctb)
        src_desc = f"ctb:{args.ctb}"
    else:
        w, vocab_pieces = load_weights_from_hf(args.hf_dir)
        src_desc = f"hf:{args.hf_dir}"
    t_load = time.perf_counter() - t0

    audio = load_wav_16k_mono(args.wav)
    chunks = split_audio_chunks(audio)
    prompt_ids = [13764, 7, 4, 5, MODE_IDS[args.mode], LANG_IDS[args.lang]]

    t_inf0 = time.perf_counter()
    chunk_texts: list[str] = []
    all_generated: list[int] = []
    first_dump: dict | None = None

    for ci, chunk in enumerate(chunks):
        mel = extract_mel(chunk, w["audio.mel_fb"], w["audio.hann"], dither=args.dither)
        sub = run_subsampler(mel, w)
        enc_l0, enc_out, enc_proj = run_encoder(sub, w)
        gen_ids, logits0 = run_decoder_greedy(enc_proj, w, prompt_ids, max_length=args.max_length)
        text = decode_tokens(gen_ids, vocab_pieces)
        chunk_texts.append(text)
        all_generated.extend(gen_ids)

        if ci == 0 and args.dump_dir is not None:
            args.dump_dir.mkdir(parents=True, exist_ok=True)
            mel.astype("<f4").tofile(args.dump_dir / "mel.f32")
            sub.astype("<f4").tofile(args.dump_dir / "sub.f32")
            enc_l0.astype("<f4").tofile(args.dump_dir / "enc_l0.f32")
            enc_out.astype("<f4").tofile(args.dump_dir / "enc_out.f32")
            enc_proj.astype("<f4").tofile(args.dump_dir / "enc_proj.f32")
            logits0.astype("<f4").tofile(args.dump_dir / "dec_logits0.f32")
            first_dump = {
                "mel_shape": list(mel.shape),
                "sub_shape": list(sub.shape),
                "enc_l0_shape": list(enc_l0.shape),
                "enc_out_shape": list(enc_out.shape),
                "enc_proj_shape": list(enc_proj.shape),
                "dec_logits0_shape": list(logits0.shape),
                "top5_logits0": [
                    {"id": int(idx), "logit": float(logits0[idx])}
                    for idx in np.argsort(logits0)[-5:][::-1]
                ],
            }

    sep = "" if is_cjk_join(args.lang, chunk_texts) else " "
    full_text = sep.join(t for t in chunk_texts if t)
    t_inf = time.perf_counter() - t_inf0

    if args.dump_dir is not None:
        tok_meta = {
            "source": src_desc,
            "wav": str(args.wav),
            "lang": args.lang,
            "mode": args.mode,
            "dither": args.dither,
            "prompt_ids": prompt_ids,
            "generated_ids": all_generated,
            "text": full_text,
            "shapes": first_dump,
        }
        with open(args.dump_dir / "tokens.json", "w", encoding="utf-8") as f:
            json.dump(tok_meta, f, ensure_ascii=False, indent=2)

    print(full_text)
    print(
        f"[ref] src={src_desc} audio={len(audio)/16000:.2f}s chunks={len(chunks)} "
        f"tokens={len(all_generated)} load={t_load:.2f}s infer={t_inf:.2f}s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
