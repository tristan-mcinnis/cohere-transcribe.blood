<div align="center">

# cohere-transcribe.blood

**Offline multilingual speech-to-text for [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) in [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and Apple Metal**

**410 KB** binary · **14 languages + auto-detect** · **113x real-time** (`89 ms` warm `serve`) · **275 MiB** mixed-precision Q4_64 or **845 MiB** FP16 · Zero `.Net` capability

<p>
  <a href="https://github.com/tristan-mcinnis/cohere-transcribe.blood/stargazers"><img src="https://img.shields.io/github/stars/tristan-mcinnis/cohere-transcribe.blood?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/Blood-0.0.22-E81728?style=flat-square" alt="Blood 0.0.22">
  <img src="https://img.shields.io/badge/Apple_Silicon-Metal-111111?style=flat-square" alt="Apple Silicon Metal">
  <img src="https://img.shields.io/badge/binary-410_KB-E81728?style=flat-square" alt="410 KB binary">
  <img src="https://img.shields.io/badge/speed-113x_realtime-E81728?style=flat-square" alt="113x real-time">
  <img src="https://img.shields.io/badge/serve-89_ms-111111?style=flat-square" alt="89 ms serve mode">
  <img src="https://img.shields.io/badge/languages-14_%2B_auto-111111?style=flat-square" alt="14 languages plus auto">
  <img src="https://img.shields.io/badge/network-zero_.Net_cap-111111?style=flat-square" alt="Zero network capability">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue?style=flat-square" alt="Apache 2.0 License"></a>
</p>

<p>
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#local-browser-demo"><b>Browser Demo</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#accuracy"><b>Accuracy</b></a> ·
  <a href="#zero-network-access"><b>Zero Network</b></a> ·
  <a href="DESIGN.md"><b>Design</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contribute</b></a>
</p>

<p>
  <img src="assets/preview.jpg" alt="cohere-transcribe.blood preview" width="760">
</p>

</div>

---

`cohere-transcribe.blood` is an offline multilingual speech-to-text engine for Apple Silicon written from scratch in [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and custom Metal shaders (2,868 lines of Blood + 999 lines of Metal + a 262-line Objective-C ARC Metal bridge; zero C++, zero PyTorch at runtime). It runs [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M params: Conv2D 8x subsampler, 24-layer Macaron FastConformer encoder, 4-layer GQA/MHA Transformer decoder), compiles to a **410 KB** binary (`419,614` bytes, weights separate), and enforces zero network access at the compiler level.

Architecture inspired by [Heman10x-NGU/whisper.blood](https://github.com/Heman10x-NGU/whisper.blood) (Blood + C23 `#embed` Metal shaders + zero `.Net` capability) and [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (self-contained binary container + mixed-precision INT4-g64 quantization).

## Quick start

Requires an Apple Silicon Mac (tested on Apple M5, macOS 26.5.2), Xcode Command Line Tools, and [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22). Weight conversion requires Python 3 + NumPy.

```sh
# 1. Install Blood 0.0.22
curl -fsSL https://github.com/anomalyco/blood/raw/v0.0.22/tools/install/install.sh -o /tmp/blood-install.sh
sh /tmp/blood-install.sh --version 0.0.22
export PATH="$HOME/.blood/bin:$PATH"

# 2. Clone and build
git clone https://github.com/tristan-mcinnis/cohere-transcribe.blood && cd cohere-transcribe.blood
blood build ct.main --release -o cohere_transcribe
./cohere_transcribe selfcheck

# 3. Download Cohere Transcribe 2.0 Nano weights + a sample WAV from Hugging Face
mkdir -p models/hf tests/audio
curl -fL -o models/hf/model.safetensors \
  https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors
curl -fL -o models/hf/tokenizer.json \
  https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tokenizer.json
curl -fL -o tests/audio/en_us-1671__row_000110.wav \
  https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tests/audio/en_us-1671__row_000110.wav

# 4. Convert to CTB1 single-file format (choose Q4_64 at 275 MiB, FP16 at 845 MiB, or both)
python3 tools/convert.py --hf-dir models/hf --out models/cohere-nano-q4.ctb --quant q4
python3 tools/convert.py --hf-dir models/hf --out models/cohere-nano-fp16.ctb --quant fp16

# 5. Transcribe
./cohere_transcribe transcribe models/cohere-nano-q4.ctb tests/audio/en_us-1671__row_000110.wav --lang en --stats
```

Supported languages (`--lang`): `auto`, `ar`, `zh`, `nl`, `en`, `fr`, `de`, `el`, `it`, `ja`, `ko`, `pl`, `pt`, `es`, `vi`.
Transcript modes (`--mode`): `verbatim` (default, keeps fillers/repetitions) or `clean`.

Input must be 16 kHz mono 16-bit PCM WAV. Convert any audio or video file with `ffmpeg` (or drop any format straight into the [local browser demo](#local-browser-demo), which resamples in-browser with zero `ffmpeg`):

```sh
ffmpeg -i talk.mp3 -ar 16000 -ac 1 -c:a pcm_s16le talk.wav
./cohere_transcribe transcribe models/cohere-nano-fp16.ctb talk.wav --lang auto --json --stats
```

---

## Local browser demo

Try it directly in your browser with **live streaming microphone transcription** (streams every ~350 ms on Apple Metal and commits phrases automatically on pauses, plus batch record mode), drag-and-drop file upload (WAV, MP3, M4A, OGG, WebM, FLAC decoded via Web Audio API), built-in sample clips, live RTFx metrics, and hot switching between FP16 and Q4_64 models:

```sh
python3 demo/server.py
# Open http://127.0.0.1:8765
```

`demo/server.py` uses only the Python standard library and talks over stdin/stdout to `./cohere_transcribe serve <model>`. The Blood binary itself keeps zero network capability and never binds a socket.

---

## Single-file `CTB1` format & mixed-precision quantization

`tools/convert.py` packs weights, pre-folded `BatchNorm1d` depthwise convolutions, precomputed Slaney mel filterbank + symmetric Hann window, and a pre-normalized 16,384-token SentencePiece BPE vocabulary into one 256-byte-aligned `.ctb` file loaded into a single resident `MTLBuffer`:

| Mode | File Size | Quantization Strategy | Peak RSS | 5-Clip Error Rate |
|---|---:|---|---:|---:|
| `--quant fp16` | **845.4 MiB** | All 2D linears FP16, norms/biases/convs FP32 | 1,706 MB | **0.00%** (5/5 exact) |
| `--quant q4` | **275.6 MiB** | Encoder/decoder linears Q4_64 (34 B per 64 weights: FP16 scale + 32 B nibbles); conv stem, `pw2`, projector, and tied LM head kept FP16 | **566 MB** | **3.83%** |
| `--quant q4-all` | **255.7 MiB** | Same as `q4`, also quantizes `conv.pointwise_conv2` to Q4_64 | ~540 MB | — |

Recordings longer than 30 seconds are split disjointly into `<= 35 s` chunks at the quietest 100 ms RMS window (matching Cohere Transcribe's chunker) and joined with script-aware spacing (no spaces for `zh`/`ja`, spaces otherwise).

---

## Benchmarks

Measured on an **Apple M5** (32 GB unified memory, macOS 26.5.2) with `python3 bench/run_bench.py --rounds 3`. Binary size: **419,614 bytes** (`409.8 KB`). Raw JSON results are in [bench/results/latest.json](bench/results/latest.json).

### 5 multilingual golden clips (`94.42 s` total: 2 EN, 2 ZH, 1 FR)

| Engine | Model (MB) | Audio (s) | Wall (ms) | Compute (ms) | RTFx | Peak RSS (MB) | WER/CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cohere-transcribe.blood` Q4_64 (`serve` warm)** | **275.6** | 94.42 | **889.3** | **889.3** | **106.2x** | **566.5** | 3.83% |
| **`cohere-transcribe.blood` Q4_64 (cold CLI)** | **275.6** | 94.42 | 1,105.9 | 892.1 | 105.8x | **566.5** | 3.83% |
| **`cohere-transcribe.blood` FP16 (`serve` warm)** | 845.4 | 94.42 | **1,077.4** | **1,077.4** | **87.6x** | 1,706.2 | **0.00%** |
| **`cohere-transcribe.blood` FP16 (cold CLI)** | 845.4 | 94.42 | 1,584.1 | 1,118.8 | 84.4x | 1,706.2 | **0.00%** |
| NumPy CPU FP32 reference (`tests/ref_pytorch.py`) | 845.4 | 94.42 | 4,657.1 | 3,590.0 | 26.3x | 2,385.0 | 0.00% |

### Single 10.02 s clip (`en_us-1671__row_000110.wav`)

| Engine | Model (MB) | Wall (ms) | Compute (ms) | RTFx | Peak RSS (MB) | WER |
|---|---:|---:|---:|---:|---:|---:|
| **`cohere-transcribe.blood` Q4_64 (`serve` warm)** | **275.6** | **88.7** | **88.7** | **113.0x** | **566.5** | **0.00%** |
| **`cohere-transcribe.blood` FP16 (`serve` warm)** | 845.4 | **112.5** | **112.5** | **89.1x** | 1,706.2 | **0.00%** |
| `cohere-transcribe.blood` Q4_64 (cold CLI) | 275.6 | 133.5 | 90.1 | 111.2x | 566.5 | 0.00% |
| `cohere-transcribe.blood` FP16 (cold CLI) | 845.4 | 239.4 | 121.3 | 82.6x | 1,706.2 | 0.00% |
| NumPy CPU FP32 reference | 845.4 | 653.2 | 420.0 | 23.9x | 2,012.5 | 0.00% |

---

## Accuracy

### Stage-by-stage FP32 parity (`gate0_run dump` vs FP32 reference on `en_us-1671`)

| Stage | Elements | Max Abs Err | Mean Abs Err | Cosine Sim | Status |
|---|---:|---:|---:|---:|---|
| `mel.f32` (STFT + Slaney mel + norm) | 128,256 | `3.55e-04` | `1.11e-05` | `1.000000` | PASS |
| `sub.f32` (3-stage Conv2D 8x subsampler) | 96,768 | `2.10e-05` | `1.88e-06` | `1.000000` | PASS |
| `enc_l0.f32` (FastConformer layer 0) | 96,768 | `3.15e-05` | `2.29e-06` | `1.000000` | PASS |
| `enc_out.f32` (24 layers + final RMSNorm) | 96,768 | `6.72e-05` | `8.71e-07` | `1.000000` | PASS |
| `enc_proj.f32` (encoder bridge projector) | 129,024 | `5.22e-04` | `4.82e-06` | `1.000000` | PASS |
| `dec_logits0.f32` (4 decoder layers + LM head) | 16,384 | `6.74e-04` | `1.36e-04` | `1.000000` | PASS (`top1 = 10994`) |

### End-to-end multilingual parity vs `tests/samples.json`

- **FP16 (`cohere-nano-fp16.ctb`)**: **5/5 EXACT** character-for-character match across `en_us-1671`, `en_us-1852`, `cmn_hans_cn-1972`, `cmn_hans_cn-1759`, and `fr_fr-1735` (**0.00%** aggregate error rate, 0/209 edits), plus `--lang auto` exact detection on EN, ZH, and FR.
- **Q4_64 (`cohere-nano-q4.ctb`)**: **3.83%** aggregate error rate across all 5 clips (2/5 exact, minor proper-noun/punctuation edits on the long clips) at 3.1x smaller model size and 3.0x lower RAM.

---

## Zero network access

`src/package.blood` declares only `caps: [.Env, .Fs, .Stdio]` (no `.Net` capability), so the Blood compiler rejects network calls in engine code. Because `src/metal_bridge.m` sits outside Blood's capability checker, `bash tests/check_no_net.sh` verifies all four layers:

1. Attempting to provide `std.sys.Net` without `.Net` fails to compile, and no manifest declares `.Net`.
2. `src/metal_bridge.{m,h}` include only Metal, Foundation, and standard C headers.
3. `nm -u ./cohere_transcribe` reports **0** `socket`, `connect`, `getaddrinfo`, `nw_`, `CFNetwork`, or `NSURL` symbols.
4. Running under `sandbox-exec -p '(version 1)(allow default)(deny network*)'` produces byte-identical output.

---

## CLI & `serve` protocol

```sh
./cohere_transcribe selfcheck
./cohere_transcribe info MODEL.ctb
./cohere_transcribe transcribe MODEL.ctb AUDIO.wav [--lang auto|en|zh|...] [--mode verbatim|clean] [--json] [--stats]
./cohere_transcribe serve MODEL.ctb [--lang auto|en|zh|...] [--mode verbatim|clean]
```

In `serve` mode, the binary prints `ready`, keeps the GPU buffers and pipelines loaded, reads one request per line (`PATH`, `PATH<TAB>LANG`, or `PATH<TAB>LANG<TAB>MODE`), and answers `ok<TAB>TEXT` or `err<TAB>MESSAGE`.

---

## Running tests & benchmarks

```sh
./tests/verify.sh all          # m0 (check/test/lint) -> m1 (release builds) -> m2 (parity) -> m3 (no-net) -> m4 (demo) -> m5 (quick bench)
python3 bench/run_bench.py --rounds 3
```

---

## Current limits

Supports `CohereLabs/cohere-transcribe-2.0-nano` on Apple Silicon Metal (greedy decoding, 14 languages + auto-detect, verbatim/clean modes, FP16 and mixed-precision Q4_64 weights, >30 s quiet-window chunking, CLI + `serve` + local browser demo). Optional 80 ms CTC / 10 ms boundary word-timestamp heads (`aux_ctc.*`), batched multi-chunk decoding, beam search, and CUDA/Vulkan backends are not implemented yet. Note that Blood `0.0.22` is early pre-alpha software and is not intended for production use. See [DESIGN.md](DESIGN.md) and [docs/NOTES.md](docs/NOTES.md) for binary format and Metal kernel details.

## Contributing

PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the test checklist and open areas.

## License

Apache 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
