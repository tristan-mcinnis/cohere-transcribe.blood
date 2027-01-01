# Engineering Notes

## Model architecture (`cohere-transcribe-2.0-nano`)

`CohereLabs/cohere-transcribe-2.0-nano` (~456M parameters) pairs a deep FastConformer encoder with a lightweight GQA Transformer decoder:

- **Audio frontend:** 16 kHz mono PCM, 400-sample symmetric Hann window, 512-point FFT, 160-sample hop (10 ms), 128-bin Slaney area-normalized log-mel spectrogram with per-feature mean/std normalization (zero dither at inference, matching NeMo).
- **Subsampler:** 3-stage depthwise-separable Conv2D (`pre.c0..c6`, stride 2 per stage = 8x downsampling, 80 ms per encoder frame) followed by linear projection to `d_enc = 768`.
- **Encoder:** 24 Conformer blocks (`d_enc = 768`, 8 heads, `head_dim = 96`, SwiGLU FFN `2304`, depthwise conv `k = 9`, bidirectional self-attention with per-head QK-RMSNorm and half-split RoPE `theta = 10000`, `rms_norm_eps = 2.44140625e-10`).
- **Projector:** `768 -> 1024` linear bridge (`proj.w`).
- **Decoder:** 4 Transformer blocks (`d_dec = 1024`, 8 query heads, 4 KV heads for self-attention GQA, 8 heads for cross-attention, `head_dim = 128`, SwiGLU FFN `3072`, tied 16,384-token embedding/LM head).
- **Prompt & decoding:** exact 6-token prompt `[13764, 7, 4, 5, mode_id, lang_id]` where `mode_id` is `221` (verbatim) or `222` (clean) and `lang_id` selects `auto` or one of 14 languages. Greedy argmax until EOS (`3`) or length `512`.

## CTB1 container and weight preparation

`tools/convert.py` packs all 786 tensors, audio constants, and pre-normalized UTF-8 vocabulary pieces into one `.ctb` file (`DESIGN.md`):

- **BatchNorm folding:** Every encoder `conv.batch_norm` (`eps = 1e-5`) is folded into `conv.depthwise_conv` weight and bias in FP64 before storing as FP32. That removes 24 runtime normalization passes with zero precision loss.
- **Single-buffer GPU upload:** Every tensor payload is 256-byte aligned inside the `.ctb` file. `Model.open` copies `[data_base .. file_len]` in one call into a single `MTLBuffer` and indexes tensors by byte offset.
- **Mixed-precision `Q4_64`:** Quantizing encoder and decoder linear layers to 4-bit group-64 (34 bytes per 64 weights: 1 FP16 scale + 32 nibble bytes) shrinks the model from `~845 MB` (FP16) to `~276 MB` (Q4_64) while keeping embeddings, subsampler convolutions, projector, norms, and depthwise convolutions in FP16/FP32.

## Numerical precision and parity targets

`tests/check_parity.py` validates every stage of the Metal pipeline against the pure-NumPy FP32 reference (`tests/ref_pytorch.py`, dither=0):

- Checked tensors: `mel.f32`, `sub.f32`, `enc_l0.f32`, `enc_out.f32`, `enc_proj.f32`, `dec_logits0.f32`.
- Acceptance threshold: cosine similarity `>= 0.999` across all stages, finite values only, and identical top-1 greedy token on `dec_logits0.f32`.
- Activations stay in FP32 throughout the encoder and decoder; KV caches are stored in FP16 (`[layer][kv_head][cap][128]`), which keeps memory compact while preserving exact greedy token parity on the multilingual golden clips.

## Long-audio chunking (>30 s)

For inputs longer than 480,000 samples (30 s), the engine splits disjointly inside `[idx + 480000, min(idx + 560000, L))` at the start of the 100 ms (1600-sample) window with the lowest RMS energy. Chunk transcripts join with `""` for `zh`/`ja` (or CJK-majority text) and `" "` otherwise.

## Reproducing benchmarks

Run the benchmark suite on AC power to regenerate `bench/results/latest.json`:

```sh
python3 bench/run_bench.py          # full suite (all golden clips + NumPy FP32 CPU baseline)
python3 bench/run_bench.py --quick  # fast smoke run on en_us-1671
```

The script compares cold CLI invocations (`transcribe`) and warm persistent sessions (`serve`) for both FP16 and Q4_64 against the FP32 NumPy CPU reference, recording wall time, compute latency, RTFx, peak RSS (`/usr/bin/time -l`), binary size, model size, and WER/CER.
