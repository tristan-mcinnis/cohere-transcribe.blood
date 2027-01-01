#!/usr/bin/env python3
"""Convert CohereLabs/cohere-transcribe-2.0-nano HuggingFace weights to CTB1 (.ctb).

Pure Python 3 + NumPy (no PyTorch dependency).
Follows DESIGN.md strictly:
  - 96-byte CTB1 header
  - Pre-normalized 16384-entry vocab table
  - 88-byte tensor directory entries (786 tensors total)
  - 256-byte-aligned tensor payloads (F32, F16, Q4_64)
  - Pre-folded encoder conv.batch_norm into depthwise_conv (FP64 -> F32, eps=1e-5)
  - Exact Slaney mel filterbank [128, 257] F32 and symmetric Hann window [400] F32
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# CTB1 Constants (DESIGN.md)
# ---------------------------------------------------------------------------
CTB_MAGIC = b"CTB1"
CTB_VERSION = 1

D_ENC = 768
ENC_LAYERS = 24
ENC_HEADS = 8
ENC_HEAD_DIM = 96
ENC_FF = 2304
ENC_CONV_K = 9

D_DEC = 1024
DEC_LAYERS = 4
DEC_HEADS = 8
DEC_KV_HEADS = 4
DEC_HEAD_DIM = 128
DEC_FF = 3072

VOCAB_SIZE = 16384
N_MELS = 128
SUB_CHANNELS = 256

RMS_NORM_EPS = 2.44140625e-10
ROPE_THETA = 10000.0
BATCH_NORM_EPS = 1e-5
EXPECTED_N_TENSORS = 786

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q4_64 = 2
DTYPE_NAMES = {DTYPE_F32: "F32", DTYPE_F16: "F16", DTYPE_Q4_64: "Q4_64"}


def align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def f32_to_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


# ---------------------------------------------------------------------------
# Audio constants (matching CohereAsrFeatureExtractor exactly)
# ---------------------------------------------------------------------------
def _hertz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    if isinstance(freq, np.ndarray):
        mels = 3.0 * freq / 200.0
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
        return mels
    if freq >= min_log_hertz:
        return min_log_mel + float(np.log(freq / min_log_hertz)) * logstep
    return 3.0 * freq / 200.0


def _mel_to_hertz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    if isinstance(mels, np.ndarray):
        freq = 200.0 * mels / 3.0
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
        return freq
    if mels >= min_log_mel:
        return min_log_hertz * float(np.exp(logstep * (mels - min_log_mel)))
    return 200.0 * mels / 3.0


def compute_slaney_mel_fb(
    n_fft: int = 512,
    n_mels: int = 128,
    sr: int = 16000,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Exact Slaney area-normalized mel filterbank [128, 257] F32."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hertz_to_mel_slaney(fmin)
    mel_max = _hertz_to_mel_slaney(fmax)
    mel_freqs = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= np.expand_dims(enorm, 0)
    return np.ascontiguousarray(fb.T, dtype=np.float32)


def compute_symmetric_hann(win_length: int = 400) -> np.ndarray:
    """Symmetric Hann window (periodic=False) [400] F32."""
    n = np.arange(win_length, dtype=np.float64)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (win_length - 1))
    return np.ascontiguousarray(win, dtype=np.float32)


# ---------------------------------------------------------------------------
# Safetensors reader (pure Python + NumPy + mmap)
# ---------------------------------------------------------------------------
class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = open(path, "rb")
        self._size = os.fstat(self._file.fileno()).st_size
        if self._size < 8:
            raise ValueError(f"Safetensors file too small: {path} ({self._size} bytes)")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", self._mm[:8])[0]
        if 8 + hdr_len > self._size:
            raise ValueError(f"Truncated safetensors header in {path}")
        self.header = json.loads(self._mm[8 : 8 + hdr_len].decode("utf-8"))
        self._data_base = 8 + hdr_len
        # Verify file is not truncated relative to max tensor offset
        max_end = 0
        for k, v in self.header.items():
            if k == "__metadata__":
                continue
            end = v["data_offsets"][1]
            if end > max_end:
                max_end = end
        if self._data_base + max_end > self._size:
            raise ValueError(
                f"Safetensors file appears truncated: need {self._data_base + max_end} bytes, "
                f"have {self._size} bytes"
            )

    def close(self) -> None:
        self._mm.close()
        self._file.close()

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_f32(self, key: str) -> np.ndarray:
        if key not in self.header:
            raise KeyError(f"Missing tensor in safetensors: {key}")
        info = self.header[key]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        s0, s1 = info["data_offsets"]
        buf = memoryview(self._mm)[self._data_base + s0 : self._data_base + s1]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")
        arr = arr.reshape(shape)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values found in tensor {key}")
        return arr


# ---------------------------------------------------------------------------
# Q4_64 Quantizer (DESIGN.md)
# ---------------------------------------------------------------------------
def quantize_q4_64(w: np.ndarray) -> bytes:
    """Quantize a 2D FP32 matrix [n_out, n_in] (n_in % 64 == 0) to Q4_64.

    Each 34-byte block holds 64 weights:
      - bytes 0..2: half scale = max(|w_block|) / 7.0 (0.0 if all zero)
      - bytes 2..34: 32 bytes, low nibble = even index, high nibble = odd index,
        nibble = clamp(round(w / scale), -7, 7) + 8  (in 1..15, or 8 if scale==0)
    """
    if w.ndim != 2:
        raise ValueError(f"Q4_64 requires 2D matrix, got shape {w.shape}")
    n_out, n_in = w.shape
    if n_in % 64 != 0:
        raise ValueError(f"Q4_64 requires n_in % 64 == 0, got {n_in}")
    n_blocks = n_in // 64
    blocks = np.ascontiguousarray(w, dtype=np.float32).reshape(n_out, n_blocks, 64)

    max_abs = np.max(np.abs(blocks), axis=-1)  # [n_out, n_blocks]
    scale_f16 = (max_abs / 7.0).astype("<f2")
    scale_f32 = scale_f16.astype(np.float32)  # use exact stored FP16 scale for quantization

    nonzero = scale_f32 > 0.0
    inv_scale = np.zeros_like(scale_f32)
    inv_scale[nonzero] = 1.0 / scale_f32[nonzero]

    q = np.rint(blocks * inv_scale[..., None])
    q = np.clip(q, -7.0, 7.0).astype(np.int16) + 8  # 1..15 (or 8 when scale==0)
    q_u8 = q.astype(np.uint8)

    even = q_u8[..., 0::2]
    odd = q_u8[..., 1::2]
    packed = (even & 0x0F) | ((odd & 0x0F) << 4)  # [n_out, n_blocks, 32]

    scale_bytes = scale_f16.view(np.uint8).reshape(n_out, n_blocks, 2)
    out = np.concatenate([scale_bytes, packed], axis=-1)  # [n_out, n_blocks, 34]
    return np.ascontiguousarray(out).tobytes()


def dequantize_q4_64(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Reference Q4_64 dequantizer matching DESIGN.md."""
    n_out, n_in = shape
    n_blocks = n_in // 64
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_out, n_blocks, 34)
    scale = np.ascontiguousarray(arr[..., :2]).view("<f2").astype(np.float32)  # [n_out, n_blocks, 1]
    packed = arr[..., 2:]  # [n_out, n_blocks, 32]
    low = (packed & 0x0F).astype(np.int32) - 8
    high = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    vals = np.empty((n_out, n_blocks, 64), dtype=np.float32)
    vals[..., 0::2] = low
    vals[..., 1::2] = high
    return (vals * scale).reshape(n_out, n_in)


# ---------------------------------------------------------------------------
# Vocab Table Builder (DESIGN.md)
# ---------------------------------------------------------------------------
def build_vocab_bytes(tokenizer_path: Path) -> bytes:
    """Build pre-normalized 16384-entry vocab blob per DESIGN.md.

    - 0..254: len=0
    - 255..510: len=1, byte = id - 255 (validated against <0x00>..<0xFF>)
    - 511..16383: replace '▁' (U+2581) with ASCII ' ', UTF-8 bytes
    """
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    if isinstance(vocab, dict):
        if len(vocab) != VOCAB_SIZE:
            raise ValueError(f"Expected vocab size {VOCAB_SIZE}, got {len(vocab)}")
        inv = [""] * VOCAB_SIZE
        for piece, tid in vocab.items():
            if not (0 <= tid < VOCAB_SIZE):
                raise ValueError(f"Out-of-range token id {tid} for {piece!r}")
            inv[tid] = piece
    elif isinstance(vocab, list):
        if len(vocab) != VOCAB_SIZE:
            raise ValueError(f"Expected vocab size {VOCAB_SIZE}, got {len(vocab)}")
        inv = [item[0] if isinstance(item, (list, tuple)) else item for item in vocab]
    else:
        raise ValueError(f"Unexpected tokenizer vocab type: {type(vocab)}")

    # Validate byte-fallback range 255..510
    for tid in range(255, 511):
        expected = f"<0x{tid - 255:02X}>"
        if inv[tid] != expected:
            raise ValueError(f"Token {tid}: expected {expected!r}, got {inv[tid]!r}")

    chunks: list[bytes] = []
    for tid in range(VOCAB_SIZE):
        if tid <= 254:
            b = b""
        elif tid <= 510:
            b = bytes([tid - 255])
        else:
            b = inv[tid].replace("\u2581", " ").encode("utf-8")
        if len(b) > 0xFFFF:
            raise ValueError(f"Vocab entry {tid} too long: {len(b)} bytes")
        chunks.append(struct.pack("<H", len(b)))
        if b:
            chunks.append(b)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Tensor Packing & Conversion
# ---------------------------------------------------------------------------
def fold_conv_batchnorm_fp64(
    dw_w: np.ndarray,
    dw_b: np.ndarray,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = BATCH_NORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm1d into Depthwise Conv1d weights/bias in FP64, cast to F32."""
    w64 = dw_w.reshape(D_ENC, ENC_CONV_K).astype(np.float64)
    b64 = dw_b.reshape(D_ENC).astype(np.float64)
    gamma = bn_w.reshape(D_ENC).astype(np.float64)
    beta = bn_b.reshape(D_ENC).astype(np.float64)
    mean = bn_mean.reshape(D_ENC).astype(np.float64)
    var = bn_var.reshape(D_ENC).astype(np.float64)

    scale = gamma / np.sqrt(var + eps)
    w_folded = (w64 * scale[:, None]).astype(np.float32)
    b_folded = ((b64 - mean) * scale + beta).astype(np.float32)
    return np.ascontiguousarray(w_folded), np.ascontiguousarray(b_folded)


def encode_tensor(arr: np.ndarray, dtype: int, expected_shape: tuple[int, ...], name: str) -> bytes:
    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"Tensor {name}: expected shape {expected_shape}, got {arr.shape}")
    if dtype == DTYPE_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dtype == DTYPE_F16:
        arr16 = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(arr16)):
            raise ValueError(f"Overflow to Inf/NaN casting {name} to FP16")
        return arr16.tobytes()
    if dtype == DTYPE_Q4_64:
        return quantize_q4_64(arr)
    raise ValueError(f"Unknown dtype {dtype}")


def collect_tensors(reader: SafetensorsReader, quant: str) -> list[tuple[str, int, tuple[int, ...], bytes]]:
    """Build the canonical 786 tensors in exact DESIGN.md order."""
    lin_dtype = DTYPE_F16 if quant == "fp16" else DTYPE_Q4_64
    pw2_dtype = DTYPE_Q4_64 if quant == "q4-all" else DTYPE_F16

    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add(name: str, arr: np.ndarray, dtype: int, expected_shape: tuple[int, ...]) -> None:
        if len(name.encode("ascii")) > 48:
            raise ValueError(f"Tensor name exceeds 48 bytes: {name}")
        payload = encode_tensor(arr, dtype, expected_shape, name)
        tensors.append((name, dtype, expected_shape, payload))

    # 1. Audio constants (2)
    add("audio.mel_fb", compute_slaney_mel_fb(), DTYPE_F32, (N_MELS, 257))
    add("audio.hann", compute_symmetric_hann(), DTYPE_F32, (400,))

    # 2. Pre-encode Conv2D Subsampler (12) — always F32/F16
    add("pre.c0.w", reader.get_f32("encoder.pre_encode.conv.0.weight"), DTYPE_F32, (256, 1, 3, 3))
    add("pre.c0.b", reader.get_f32("encoder.pre_encode.conv.0.bias"), DTYPE_F32, (256,))
    add("pre.c2.w", reader.get_f32("encoder.pre_encode.conv.2.weight").reshape(256, 3, 3), DTYPE_F32, (256, 3, 3))
    add("pre.c2.b", reader.get_f32("encoder.pre_encode.conv.2.bias"), DTYPE_F32, (256,))
    add("pre.c3.w", reader.get_f32("encoder.pre_encode.conv.3.weight").reshape(256, 256), DTYPE_F16, (256, 256))
    add("pre.c3.b", reader.get_f32("encoder.pre_encode.conv.3.bias"), DTYPE_F32, (256,))
    add("pre.c5.w", reader.get_f32("encoder.pre_encode.conv.5.weight").reshape(256, 3, 3), DTYPE_F32, (256, 3, 3))
    add("pre.c5.b", reader.get_f32("encoder.pre_encode.conv.5.bias"), DTYPE_F32, (256,))
    add("pre.c6.w", reader.get_f32("encoder.pre_encode.conv.6.weight").reshape(256, 256), DTYPE_F16, (256, 256))
    add("pre.c6.b", reader.get_f32("encoder.pre_encode.conv.6.bias"), DTYPE_F32, (256,))
    add("pre.out.w", reader.get_f32("encoder.pre_encode.out.weight"), DTYPE_F16, (768, 4096))
    add("pre.out.b", reader.get_f32("encoder.pre_encode.out.bias"), DTYPE_F32, (768,))

    # 3. Encoder Layers 0..23 (29 each = 696)
    for i in range(ENC_LAYERS):
        p = f"encoder.layers.{i}"
        add(f"e.{i}.n1", reader.get_f32(f"{p}.norm_feed_forward1.weight"), DTYPE_F32, (768,))
        add(f"e.{i}.f1g.w", reader.get_f32(f"{p}.feed_forward1.gate_proj.weight"), lin_dtype, (2304, 768))
        add(f"e.{i}.f1g.b", reader.get_f32(f"{p}.feed_forward1.gate_proj.bias"), DTYPE_F32, (2304,))
        add(f"e.{i}.f1u.w", reader.get_f32(f"{p}.feed_forward1.up_proj.weight"), lin_dtype, (2304, 768))
        add(f"e.{i}.f1u.b", reader.get_f32(f"{p}.feed_forward1.up_proj.bias"), DTYPE_F32, (2304,))
        add(f"e.{i}.f1d.w", reader.get_f32(f"{p}.feed_forward1.down_proj.weight"), lin_dtype, (768, 2304))
        add(f"e.{i}.f1d.b", reader.get_f32(f"{p}.feed_forward1.down_proj.bias"), DTYPE_F32, (768,))

        add(f"e.{i}.na", reader.get_f32(f"{p}.norm_self_att.weight"), DTYPE_F32, (768,))
        add(f"e.{i}.q.w", reader.get_f32(f"{p}.self_attn.linear_q.weight"), lin_dtype, (768, 768))
        add(f"e.{i}.k.w", reader.get_f32(f"{p}.self_attn.linear_k.weight"), lin_dtype, (768, 768))
        add(f"e.{i}.v.w", reader.get_f32(f"{p}.self_attn.linear_v.weight"), lin_dtype, (768, 768))
        add(f"e.{i}.qn", reader.get_f32(f"{p}.self_attn.q_norm.weight"), DTYPE_F32, (96,))
        add(f"e.{i}.kn", reader.get_f32(f"{p}.self_attn.k_norm.weight"), DTYPE_F32, (96,))
        add(f"e.{i}.o.w", reader.get_f32(f"{p}.self_attn.linear_out.weight"), lin_dtype, (768, 768))
        add(f"e.{i}.o.b", reader.get_f32(f"{p}.self_attn.linear_out.bias"), DTYPE_F32, (768,))

        add(f"e.{i}.nc", reader.get_f32(f"{p}.norm_conv.weight"), DTYPE_F32, (768,))
        add(
            f"e.{i}.pw1.w",
            reader.get_f32(f"{p}.conv.pointwise_conv1.weight").reshape(1536, 768),
            lin_dtype,
            (1536, 768),
        )
        add(f"e.{i}.pw1.b", reader.get_f32(f"{p}.conv.pointwise_conv1.bias"), DTYPE_F32, (1536,))

        dw_w_folded, dw_b_folded = fold_conv_batchnorm_fp64(
            reader.get_f32(f"{p}.conv.depthwise_conv.weight"),
            reader.get_f32(f"{p}.conv.depthwise_conv.bias"),
            reader.get_f32(f"{p}.conv.batch_norm.weight"),
            reader.get_f32(f"{p}.conv.batch_norm.bias"),
            reader.get_f32(f"{p}.conv.batch_norm.running_mean"),
            reader.get_f32(f"{p}.conv.batch_norm.running_var"),
            eps=BATCH_NORM_EPS,
        )
        add(f"e.{i}.dw.w", dw_w_folded, DTYPE_F32, (768, 9))
        add(f"e.{i}.dw.b", dw_b_folded, DTYPE_F32, (768,))

        add(
            f"e.{i}.pw2.w",
            reader.get_f32(f"{p}.conv.pointwise_conv2.weight").reshape(768, 768),
            pw2_dtype,
            (768, 768),
        )
        add(f"e.{i}.pw2.b", reader.get_f32(f"{p}.conv.pointwise_conv2.bias"), DTYPE_F32, (768,))

        add(f"e.{i}.n2", reader.get_f32(f"{p}.norm_feed_forward2.weight"), DTYPE_F32, (768,))
        add(f"e.{i}.f2g.w", reader.get_f32(f"{p}.feed_forward2.gate_proj.weight"), lin_dtype, (2304, 768))
        add(f"e.{i}.f2g.b", reader.get_f32(f"{p}.feed_forward2.gate_proj.bias"), DTYPE_F32, (2304,))
        add(f"e.{i}.f2u.w", reader.get_f32(f"{p}.feed_forward2.up_proj.weight"), lin_dtype, (2304, 768))
        add(f"e.{i}.f2u.b", reader.get_f32(f"{p}.feed_forward2.up_proj.bias"), DTYPE_F32, (2304,))
        add(f"e.{i}.f2d.w", reader.get_f32(f"{p}.feed_forward2.down_proj.weight"), lin_dtype, (768, 2304))
        add(f"e.{i}.f2d.b", reader.get_f32(f"{p}.feed_forward2.down_proj.bias"), DTYPE_F32, (768,))

    # 4. Encoder Final Norm & Projector (2) — always F32 / F16
    add("e.fn", reader.get_f32("encoder.final_norm.weight"), DTYPE_F32, (768,))
    add("proj.w", reader.get_f32("transf_decoder._decoder.encoder_bridge.weight"), DTYPE_F16, (1024, 768))

    # 5. Decoder Embedding / Tied LM Head (1) — always F16
    add("d.emb", reader.get_f32("transf_decoder._decoder.embedding.token_embedding.weight"), DTYPE_F16, (16384, 1024))

    # 6. Decoder Layers 0..3 (18 each = 72)
    for i in range(DEC_LAYERS):
        p = f"transf_decoder._decoder.layers.{i}"
        add(f"d.{i}.ns", reader.get_f32(f"{p}.self_norm.weight"), DTYPE_F32, (1024,))
        add(f"d.{i}.sq.w", reader.get_f32(f"{p}.self_attention.q_proj.weight"), lin_dtype, (1024, 1024))
        add(f"d.{i}.sk.w", reader.get_f32(f"{p}.self_attention.k_proj.weight"), lin_dtype, (512, 1024))
        add(f"d.{i}.sv.w", reader.get_f32(f"{p}.self_attention.v_proj.weight"), lin_dtype, (512, 1024))
        add(f"d.{i}.sqn", reader.get_f32(f"{p}.self_attention.q_norm.weight"), DTYPE_F32, (128,))
        add(f"d.{i}.skn", reader.get_f32(f"{p}.self_attention.k_norm.weight"), DTYPE_F32, (128,))
        add(f"d.{i}.so.w", reader.get_f32(f"{p}.self_attention.o_proj.weight"), lin_dtype, (1024, 1024))

        add(f"d.{i}.nc", reader.get_f32(f"{p}.cross_norm.weight"), DTYPE_F32, (1024,))
        add(f"d.{i}.cq.w", reader.get_f32(f"{p}.cross_attention.q_proj.weight"), lin_dtype, (1024, 1024))
        add(f"d.{i}.ck.w", reader.get_f32(f"{p}.cross_attention.k_proj.weight"), lin_dtype, (1024, 1024))
        add(f"d.{i}.cv.w", reader.get_f32(f"{p}.cross_attention.v_proj.weight"), lin_dtype, (1024, 1024))
        add(f"d.{i}.cqn", reader.get_f32(f"{p}.cross_attention.q_norm.weight"), DTYPE_F32, (128,))
        add(f"d.{i}.ckn", reader.get_f32(f"{p}.cross_attention.k_norm.weight"), DTYPE_F32, (128,))
        add(f"d.{i}.co.w", reader.get_f32(f"{p}.cross_attention.o_proj.weight"), lin_dtype, (1024, 1024))

        add(f"d.{i}.nf", reader.get_f32(f"{p}.ffn_norm.weight"), DTYPE_F32, (1024,))
        add(f"d.{i}.fg.w", reader.get_f32(f"{p}.ffn.gate_proj.weight"), lin_dtype, (3072, 1024))
        add(f"d.{i}.fu.w", reader.get_f32(f"{p}.ffn.up_proj.weight"), lin_dtype, (3072, 1024))
        add(f"d.{i}.fd.w", reader.get_f32(f"{p}.ffn.down_proj.weight"), lin_dtype, (1024, 3072))

    # 7. Decoder Final Norm (1)
    add("d.fn", reader.get_f32("transf_decoder._decoder.final_norm.weight"), DTYPE_F32, (1024,))

    assert len(tensors) == EXPECTED_N_TENSORS, f"Expected {EXPECTED_N_TENSORS} tensors, got {len(tensors)}"
    names = [t[0] for t in tensors]
    assert len(names) == len(set(names)), "Duplicate tensor names!"
    return tensors


def write_ctb(
    out_path: Path,
    vocab_bytes: bytes,
    tensors: list[tuple[str, int, tuple[int, ...], bytes]],
    quant: str,
) -> dict:
    quant_mode = 0 if quant == "fp16" else 1
    n_tensors = len(tensors)
    vocab_bytes_len = len(vocab_bytes)
    tensor_dir_offset = align_up(96 + vocab_bytes_len, 8)
    data_base = align_up(tensor_dir_offset + n_tensors * 88, 256)

    # Pack 96-byte header
    header = struct.pack(
        "<4s21IQ",
        CTB_MAGIC,
        CTB_VERSION,
        quant_mode,
        D_ENC,
        ENC_LAYERS,
        ENC_HEADS,
        ENC_HEAD_DIM,
        ENC_FF,
        ENC_CONV_K,
        D_DEC,
        DEC_LAYERS,
        DEC_HEADS,
        DEC_KV_HEADS,
        DEC_HEAD_DIM,
        DEC_FF,
        VOCAB_SIZE,
        N_MELS,
        SUB_CHANNELS,
        f32_to_bits(RMS_NORM_EPS),
        f32_to_bits(ROPE_THETA),
        n_tensors,
        vocab_bytes_len,
        tensor_dir_offset,
    )
    assert len(header) == 96, f"Header size mismatch: {len(header)}"

    # Compute 256-byte-aligned payload offsets and build directory entries
    cursor = data_base
    dir_entries: list[bytes] = []
    offsets: list[int] = []
    for name, dtype, shape, payload in tensors:
        data_offset = align_up(cursor, 256)
        data_bytes = len(payload)
        offsets.append(data_offset)
        name_bytes = name.encode("ascii").ljust(48, b"\x00")
        dims4 = list(shape) + [0] * (4 - len(shape))
        entry = struct.pack(
            "<48s6I2Q",
            name_bytes,
            dtype,
            len(shape),
            dims4[0],
            dims4[1],
            dims4[2],
            dims4[3],
            data_offset,
            data_bytes,
        )
        assert len(entry) == 88
        dir_entries.append(entry)
        cursor = data_offset + data_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(vocab_bytes)
        pad_dir = tensor_dir_offset - (96 + vocab_bytes_len)
        if pad_dir:
            f.write(b"\x00" * pad_dir)
        for entry in dir_entries:
            f.write(entry)
        pad_data = data_base - (tensor_dir_offset + n_tensors * 88)
        if pad_data:
            f.write(b"\x00" * pad_data)
        pos = data_base
        for (_, _, _, payload), off in zip(tensors, offsets):
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(payload)
            pos = off + len(payload)
    os.replace(tmp_path, out_path)

    return {
        "file_bytes": pos,
        "data_base": data_base,
        "tensor_dir_offset": tensor_dir_offset,
        "vocab_bytes_len": vocab_bytes_len,
        "n_tensors": n_tensors,
        "quant_mode": quant_mode,
    }


def verify_ctb(path: Path) -> None:
    """Read back and validate header, vocab, directory, and alignment invariants."""
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        hdr = f.read(96)
        fields = struct.unpack("<4s21IQ", hdr)
        magic, ver, qmode = fields[0], fields[1], fields[2]
        assert magic == CTB_MAGIC, f"Bad magic: {magic!r}"
        assert ver == CTB_VERSION, f"Bad version: {ver}"
        assert qmode in (0, 1), f"Bad quant_mode: {qmode}"
        rms_bits, rope_bits, n_tensors, vocab_bytes_len, dir_off = fields[18], fields[19], fields[20], fields[21], fields[22]
        assert rms_bits == 0x2F8637BD, f"Bad rms_norm_eps bits: {hex(rms_bits)}"
        assert rope_bits == 0x461C4000, f"Bad rope_theta bits: {hex(rope_bits)}"
        assert n_tensors == EXPECTED_N_TENSORS, f"Bad n_tensors: {n_tensors}"
        assert dir_off == align_up(96 + vocab_bytes_len, 8), "Bad tensor_dir_offset"

        # Verify vocab parses cleanly into exactly 16384 pieces
        vocab_raw = f.read(vocab_bytes_len)
        vp = 0
        for tid in range(VOCAB_SIZE):
            tlen = struct.unpack_from("<H", vocab_raw, vp)[0]
            vp += 2
            piece = vocab_raw[vp : vp + tlen]
            vp += tlen
            if tid <= 254:
                assert tlen == 0, f"Special token {tid} should have len 0, got {tlen}"
            elif tid <= 510:
                assert tlen == 1 and piece[0] == tid - 255, f"Byte token {tid} mismatch"
        assert vp == vocab_bytes_len, f"Vocab bytes trailing garbage: {vp} != {vocab_bytes_len}"

        # Verify directory entries and alignment
        data_base = align_up(dir_off + n_tensors * 88, 256)
        f.seek(dir_off)
        prev_end = data_base
        for idx in range(n_tensors):
            rec = f.read(88)
            name_raw, dtype, ndims, d0, d1, d2, d3, doff, dbytes = struct.unpack("<48s6I2Q", rec)
            name = name_raw.split(b"\x00", 1)[0].decode("ascii")
            assert dtype in (DTYPE_F32, DTYPE_F16, DTYPE_Q4_64), f"Bad dtype {dtype} on {name}"
            assert 1 <= ndims <= 4, f"Bad ndims {ndims} on {name}"
            assert doff % 256 == 0, f"Tensor {name} not 256-byte aligned: {doff}"
            assert doff >= prev_end, f"Tensor {name} overlaps previous tensor"
            assert doff + dbytes <= file_size, f"Tensor {name} exceeds file size"
            dims = [d for d in (d0, d1, d2, d3)[:ndims]]
            n_elems = 1
            for d in dims:
                n_elems *= d
            if dtype == DTYPE_F32:
                assert dbytes == n_elems * 4, f"{name}: F32 size mismatch"
            elif dtype == DTYPE_F16:
                assert dbytes == n_elems * 2, f"{name}: F16 size mismatch"
            elif dtype == DTYPE_Q4_64:
                assert ndims == 2 and dims[1] % 64 == 0
                assert dbytes == dims[0] * (dims[1] // 64) * 34, f"{name}: Q4_64 size mismatch"
            prev_end = doff + dbytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Cohere Transcribe 2.0 Nano HF weights to CTB1 (.ctb)")
    ap.add_argument("--hf-dir", type=Path, required=True, help="Directory with model.safetensors and tokenizer.json")
    ap.add_argument("--out", type=Path, required=True, help="Output .ctb file path")
    ap.add_argument(
        "--quant",
        choices=["fp16", "q4", "q4-all"],
        default="fp16",
        help="Quantization mode: fp16 (default), q4 (mixed precision), q4-all (also quantize e.*.pw2.w)",
    )
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional explicit path to tokenizer.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    st_path = args.hf_dir / "model.safetensors"
    tok_path = args.tokenizer if args.tokenizer is not None else (args.hf_dir / "tokenizer.json")
    if not st_path.is_file():
        print(f"ERROR: missing {st_path}", file=sys.stderr)
        return 1
    if not tok_path.is_file():
        print(f"ERROR: missing {tok_path}", file=sys.stderr)
        return 1

    vocab_bytes = build_vocab_bytes(tok_path)
    with SafetensorsReader(st_path) as reader:
        tensors = collect_tensors(reader, args.quant)

    meta = write_ctb(args.out, vocab_bytes, tensors, args.quant)
    verify_ctb(args.out)
    elapsed = time.perf_counter() - t0

    # Breakdown by dtype
    counts = {DTYPE_F32: 0, DTYPE_F16: 0, DTYPE_Q4_64: 0}
    elems = {DTYPE_F32: 0, DTYPE_F16: 0, DTYPE_Q4_64: 0}
    nbytes = {DTYPE_F32: 0, DTYPE_F16: 0, DTYPE_Q4_64: 0}
    for _, dt, shape, payload in tensors:
        counts[dt] += 1
        e = 1
        for d in shape:
            e *= d
        elems[dt] += e
        nbytes[dt] += len(payload)

    total_elems = sum(elems.values())
    total_mb = meta["file_bytes"] / (1024 * 1024)
    print(f"Wrote {args.out} ({meta['file_bytes']:,} bytes / {total_mb:.2f} MiB) in {elapsed:.2f}s")
    print(f"  quant       : {args.quant} (header quant_mode={meta['quant_mode']})")
    print(f"  tensors     : {meta['n_tensors']} (total elements: {total_elems:,})")
    print(f"  vocab       : {VOCAB_SIZE} entries ({meta['vocab_bytes_len']:,} bytes)")
    print(f"  layout      : dir@{meta['tensor_dir_offset']:,}, data_base@{meta['data_base']:,}")
    print("  breakdown   :")
    for dt in (DTYPE_F32, DTYPE_F16, DTYPE_Q4_64):
        if counts[dt]:
            print(
                f"    {DTYPE_NAMES[dt]:5s}: {counts[dt]:3d} tensors, "
                f"{elems[dt]:11,d} elems, {nbytes[dt] / (1024 * 1024):7.2f} MiB"
            )
    print("  verified    : OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
