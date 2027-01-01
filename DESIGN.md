# cohere-transcribe.blood Design & Binary Specification

Owner: Tristan

Standalone Blood 0.0.22 + Apple Metal inference engine for `CohereLabs/cohere-transcribe-2.0-nano` (456M params, FastConformer encoder + GQA/MHA Transformer decoder, 14 languages + auto-detect). Combines `whisper.blood`'s zero-network Blood + embedded Metal architecture with `tinyasr`'s self-contained single-file container and mixed-precision INT4-g64 quantization.

---

## 1. CTB1 Binary Model Format (`.ctb`)

All integers are little-endian.

### Fixed Header (96 bytes, offset `0..96`)
| Offset | Type | Field | Expected (`cohere-transcribe-2.0-nano`) |
|---:|---|---|---|
| 0 | `[u8; 4]` | `magic` | `b"CTB1"` |
| 4 | `u32` | `version` | `1` |
| 8 | `u32` | `quant_mode` | `0` = FP16, `1` = Q4_64 mixed precision |
| 12 | `u32` | `d_enc` | `768` |
| 16 | `u32` | `enc_layers` | `24` |
| 20 | `u32` | `enc_heads` | `8` |
| 24 | `u32` | `enc_head_dim` | `96` |
| 28 | `u32` | `enc_ff` | `2304` |
| 32 | `u32` | `enc_conv_k` | `9` |
| 36 | `u32` | `d_dec` | `1024` |
| 40 | `u32` | `dec_layers` | `4` |
| 44 | `u32` | `dec_heads` | `8` |
| 48 | `u32` | `dec_kv_heads` | `4` |
| 52 | `u32` | `dec_head_dim` | `128` |
| 56 | `u32` | `dec_ff` | `3072` |
| 60 | `u32` | `vocab_size` | `16384` |
| 64 | `u32` | `n_mels` | `128` |
| 68 | `u32` | `sub_channels` | `256` |
| 72 | `u32` | `rms_norm_eps_bits` | `f32::to_bits(2.44140625e-10)` (`0x2f8637bd`) |
| 76 | `u32` | `rope_theta_bits` | `f32::to_bits(10000.0)` (`0x461c4000`) |
| 80 | `u32` | `n_tensors` | `786` |
| 84 | `u32` | `vocab_bytes_len` | byte length of vocab section starting at offset 96 |
| 88 | `u64` | `tensor_dir_offset` | 8-byte-aligned offset of tensor directory (`align8(96 + vocab_bytes_len)`) |

### Vocab Section (offset `96 .. 96 + vocab_bytes_len`)
`vocab_size` consecutive entries:
- `len: u16`
- `bytes: [u8; len]`

Pre-normalized by `tools/convert.py`:
- Token IDs `0..254` (special tokens): `len = 0`
- Token IDs `255..510` (`<0x00>..<0xFF>` byte fallback): `len = 1`, byte = `id - 255`
- Token IDs `511..16383`: `"▁"` (U+2581) replaced with ASCII `" "` (`0x20`), UTF-8 bytes.

### Tensor Directory (`n_tensors` × 88 bytes at `tensor_dir_offset`)
Each 88-byte record:
| Offset | Type | Field |
|---:|---|---|
| 0 | `[u8; 48]` | `name` (ASCII, zero-padded) |
| 48 | `u32` | `dtype` (`0` = F32, `1` = F16, `2` = Q4_64) |
| 52 | `u32` | `ndims` (`1..=4`) |
| 56 | `[u32; 4]` | `dims` (unused dims = `0`) |
| 72 | `u64` | `data_offset` (absolute file offset, **256-byte aligned**) |
| 80 | `u64` | `data_bytes` (exact payload length in bytes) |
Total: **88 bytes** per record.

### Data Payloads
Starts at `data_base = align256(tensor_dir_offset + n_tensors * 88)`.
Each tensor starts at a 256-byte aligned offset (`data_offset >= data_base`).
Because every tensor is already 256-byte aligned in the file, `Model.open` copies `[data_base .. file_len]` in one `copy_to` into a single GPU `MTLBuffer` and stores `gpu_off = data_offset - data_base`.

### Q4_64 Weight Format (`dtype = 2`)
For a 2D matrix `[n_out, n_in]` where `n_in % 64 == 0`:
- `n_blocks = n_in / 64`
- `row_bytes = n_blocks * 34`
- Each 34-byte block holds 64 weights:
  - Bytes `0..2`: `half scale` (IEEE 754 FP16 LE) = `max(|w_block|) / 7.0` (`0.0` if all zero)
  - Bytes `2..34`: 32 bytes, 2 nibbles/byte (low nibble = even index `2*j`, high nibble = odd index `2*j + 1`), each nibble `u = clamp(round(w / scale), -7, 7) + 8` in `1..15` (or `8` if `scale == 0`).
- Dequantization: `w = half(int(nibble) - 8) * scale`.

---

## 2. Canonical Tensor Inventory (786 tensors)

### Audio constants (2)
- `audio.mel_fb` `[128, 257]` F32 — Slaney area-normalized mel filterbank (0..8000 Hz, sr=16000)
- `audio.hann` `[400]` F32 — symmetric Hann window (`periodic=False`)

### Pre-encode Conv2D Subsampler (12)
- `pre.c0.w` `[256, 1, 3, 3]` F32 (`encoder.pre_encode.conv.0.weight`)
- `pre.c0.b` `[256]` F32 (`encoder.pre_encode.conv.0.bias`)
- `pre.c2.w` `[256, 3, 3]` F32 (`encoder.pre_encode.conv.2.weight`, squeezed)
- `pre.c2.b` `[256]` F32 (`encoder.pre_encode.conv.2.bias`)
- `pre.c3.w` `[256, 256]` F16 (`encoder.pre_encode.conv.3.weight`, squeezed)
- `pre.c3.b` `[256]` F32 (`encoder.pre_encode.conv.3.bias`)
- `pre.c5.w` `[256, 3, 3]` F32 (`encoder.pre_encode.conv.5.weight`, squeezed)
- `pre.c5.b` `[256]` F32 (`encoder.pre_encode.conv.5.bias`)
- `pre.c6.w` `[256, 256]` F16 (`encoder.pre_encode.conv.6.weight`, squeezed)
- `pre.c6.b` `[256]` F32 (`encoder.pre_encode.conv.6.bias`)
- `pre.out.w` `[768, 4096]` F16 (`encoder.pre_encode.out.weight`)
- `pre.out.b` `[768]` F32 (`encoder.pre_encode.out.bias`)

### Encoder Layers `i = 0..23` (29 per layer = 696)
- `e.{i}.n1` `[768]` F32 (`norm_feed_forward1.weight`)
- `e.{i}.f1g.w` `[2304, 768]` F16/Q4, `e.{i}.f1g.b` `[2304]` F32 (`feed_forward1.gate_proj`)
- `e.{i}.f1u.w` `[2304, 768]` F16/Q4, `e.{i}.f1u.b` `[2304]` F32 (`feed_forward1.up_proj`)
- `e.{i}.f1d.w` `[768, 2304]` F16/Q4, `e.{i}.f1d.b` `[768]` F32 (`feed_forward1.down_proj`)
- `e.{i}.na` `[768]` F32 (`norm_self_att.weight`)
- `e.{i}.q.w` `[768, 768]` F16/Q4 (`self_attn.linear_q.weight`)
- `e.{i}.k.w` `[768, 768]` F16/Q4 (`self_attn.linear_k.weight`)
- `e.{i}.v.w` `[768, 768]` F16/Q4 (`self_attn.linear_v.weight`)
- `e.{i}.qn` `[96]` F32 (`self_attn.q_norm.weight`)
- `e.{i}.kn` `[96]` F32 (`self_attn.k_norm.weight`)
- `e.{i}.o.w` `[768, 768]` F16/Q4, `e.{i}.o.b` `[768]` F32 (`self_attn.linear_out`)
- `e.{i}.nc` `[768]` F32 (`norm_conv.weight`)
- `e.{i}.pw1.w` `[1536, 768]` F16/Q4, `e.{i}.pw1.b` `[1536]` F32 (`conv.pointwise_conv1`, squeezed)
- `e.{i}.dw.w` `[768, 9]` F32, `e.{i}.dw.b` `[768]` F32 (`conv.depthwise_conv` with `conv.batch_norm` pre-folded in FP64 using `eps = 1e-5`)
- `e.{i}.pw2.w` `[768, 768]` F16/Q4, `e.{i}.pw2.b` `[768]` F32 (`conv.pointwise_conv2`, squeezed)
- `e.{i}.n2` `[768]` F32 (`norm_feed_forward2.weight`)
- `e.{i}.f2g.w` `[2304, 768]` F16/Q4, `e.{i}.f2g.b` `[2304]` F32 (`feed_forward2.gate_proj`)
- `e.{i}.f2u.w` `[2304, 768]` F16/Q4, `e.{i}.f2u.b` `[2304]` F32 (`feed_forward2.up_proj`)
- `e.{i}.f2d.w` `[768, 2304]` F16/Q4, `e.{i}.f2d.b` `[768]` F32 (`feed_forward2.down_proj`)

### Encoder Final Norm & Projector (2)
- `e.fn` `[768]` F32 (`encoder.final_norm.weight`)
- `proj.w` `[1024, 768]` F16 (`transf_decoder._decoder.encoder_bridge.weight`)

### Decoder Embedding / Tied LM Head (1)
- `d.emb` `[16384, 1024]` F16 (`transf_decoder._decoder.embedding.token_embedding.weight`)

### Decoder Layers `i = 0..3` (18 per layer = 72)
- `d.{i}.ns` `[1024]` F32 (`self_norm.weight`)
- `d.{i}.sq.w` `[1024, 1024]` F16/Q4 (`self_attention.q_proj.weight`)
- `d.{i}.sk.w` `[512, 1024]` F16/Q4 (`self_attention.k_proj.weight`)
- `d.{i}.sv.w` `[512, 1024]` F16/Q4 (`self_attention.v_proj.weight`)
- `d.{i}.sqn` `[128]` F32 (`self_attention.q_norm.weight`)
- `d.{i}.skn` `[128]` F32 (`self_attention.k_norm.weight`)
- `d.{i}.so.w` `[1024, 1024]` F16/Q4 (`self_attention.o_proj.weight`)
- `d.{i}.nc` `[1024]` F32 (`cross_norm.weight`)
- `d.{i}.cq.w` `[1024, 1024]` F16/Q4 (`cross_attention.q_proj.weight`)
- `d.{i}.ck.w` `[1024, 1024]` F16/Q4 (`cross_attention.k_proj.weight`)
- `d.{i}.cv.w` `[1024, 1024]` F16/Q4 (`cross_attention.v_proj.weight`)
- `d.{i}.cqn` `[128]` F32 (`cross_attention.q_norm.weight`)
- `d.{i}.ckn` `[128]` F32 (`cross_attention.k_norm.weight`)
- `d.{i}.co.w` `[1024, 1024]` F16/Q4 (`cross_attention.o_proj.weight`)
- `d.{i}.nf` `[1024]` F32 (`ffn_norm.weight`)
- `d.{i}.fg.w` `[3072, 1024]` F16/Q4 (`ffn.gate_proj.weight`)
- `d.{i}.fu.w` `[3072, 1024]` F16/Q4 (`ffn.up_proj.weight`)
- `d.{i}.fd.w` `[1024, 3072]` F16/Q4 (`ffn.down_proj.weight`)

### Decoder Final Norm (1)
- `d.fn` `[1024]` F32 (`transf_decoder._decoder.final_norm.weight`)

---

## 3. Metal Kernel Contracts (`src/kernels/`)

All kernels are compiled into one embedded MSL library in `src/metal_bridge.m` via C23 `#embed`.

Function constants (passed via `uint32_t consts[4]`):
- `FC_BIAS` (index 0): `bool` — add bias vector in matmul
- `FC_ACT` (index 1): `uint` — `0 = none`, `1 = silu` (used where applicable)
- `FC_XA` (index 2): `uint` — probed simdgroup XOR mask A
- `FC_XB` (index 3): `uint` — probed simdgroup XOR mask B

Buffer conventions:
- Activations are FP32 throughout; KV caches are FP16.
- Encoder matmuls use `mm_enc_f16`, `mm_enc_q4`, `mm_enc_f32` (64×64 output tiles).
- Decoder 1-row matmuls use `mm_dec_f16_r1`, `mm_dec_q4_r1` (4 simdgroups × 4 cols = 16 cols/TG).
- `enc_attn`: bidirectional MHA (`head_dim=96`, 8 heads, scale=`1/sqrt(96)`), 1 TG (128 threads = 4 simdgroups) per `(head, q_block)` or 1 TG (32 threads) per `(head, t)` over `0..T_valid-1`.
- `dec_attn`: 1 TG (4 simdgroups for self-attn, 8 simdgroups for cross-attn) per `head` (`head_dim=128`, 4 floats/lane), supports GQA (`kv_head = head * n_kv_heads / n_heads`), reads FP16 KV cache `[layer][kv_head][cap][128]`.
- `qk_norm_rope`: per-head RMSNorm + optional half-split RoPE (`apply_rope != 0`), 1 TG per `(t, head)` with `head_dim` threads (96 for encoder, 128 for decoder).

---

## 4. Prompt, Languages & Long-Audio Chunking

- Exact 6-token prompt: `[13764, 7, 4, 5, mode_id, lang_id]`
  - `mode_id`: `221` (`verbatim`, default) or `222` (`clean`)
  - `lang_id`: `auto=21`, `ar=28`, `zh=50`, `nl=60`, `en=62`, `fr=69`, `de=76`, `el=77`, `it=97`, `ja=98`, `ko=110`, `pl=148`, `pt=149`, `es=169`, `vi=194`
- Stop token: `3` (`<|endoftext|>`), max total decoder length: `512`.
- Long audio (`L > 480,000` samples = 30s): split disjointly in `[idx + 480000, min(idx + 560000, L))` at the start of the 1600-sample (100ms) window with minimum RMS energy. Join chunk texts with `""` for `zh`/`ja` (or CJK-majority output), else `" "`.
