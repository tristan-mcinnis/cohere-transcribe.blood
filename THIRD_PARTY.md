# Third-party code, models, and inspiration

## Architecture and code heritage

- **[whisper.blood](https://github.com/Heman10x-NGU/whisper.blood)** (MIT License, Copyright (c) 2026 Hemant): The Blood + embedded Apple Metal engine architecture, the Objective-C Metal bridge (`src/metal_bridge.h`, `src/metal_bridge.m`, `src/metal.blood`), the 4-layer zero-network verification pattern (`tests/check_no_net.sh`), the `gate0` kernel parity harness, the staged verification runner (`tests/verify.sh`), and the benchmark layout (`bench/run_bench.py`) are adapted from `whisper.blood`.
- **llama.blood** (MIT License, Copyright (c) 2026 Hemant) and **blood-metal** (MIT License, Copyright (c) 2026 blood-metal contributors): Original design of the Blood Objective-C Metal shim and simdgroup matmul kernels carried forward via `whisper.blood`.
- **[tinyasr](https://github.com/dkaraush/tinyasr)**: Inspiration for the self-contained single-file binary model container (`CTB1`, packing audio constants, pre-normalized vocabulary, and 256-byte-aligned tensor payloads in one file) and mixed-precision INT4 group-64 (`Q4_64`) quantization with FP16 sensitive layers.
- **[Blood](https://github.com/anomalyco/blood)** (`v0.0.22`, by anomalyco): The systems programming language and capability system (`.Env`, `.Fs`, `.Stdio`, and compile-time omission of `.Net`) used to build the standalone engine.

## Models and weights

- **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)**: Apache License 2.0, by Cohere Labs. The 456M-parameter FastConformer + GQA Transformer architecture, model weights, tokenizer, 6-token prompt schema, and golden multilingual FLEURS reference metadata (`tests/samples.json`) come from this release. Model weight files (`.safetensors`, `.ctb`) are not committed to this repository.

## Data

- **FLEURS** (Few-shot Learning Evaluation of Universal Representations of Speech): CC BY 4.0, by Alexis Conneau et al. The golden English, Chinese, and French reference WAV clips referenced by `tests/samples.json` originate from FLEURS test splits and are kept out of git via `.gitignore`.

## License texts

- Apache License 2.0: see `LICENSE` in the repository root and <https://www.apache.org/licenses/LICENSE-2.0>.
- MIT License (applying to the `whisper.blood`, `llama.blood`, and `blood-metal` components noted above):

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
