# Contributing to cohere-transcribe.blood

Keep PRs small and focused on one change. If a PR adds a new Metal kernel, a new quantization format, and a CLI feature at the same time, split it into separate PRs.

## High-impact areas for PRs

- **Apple Silicon kernel tuning:** profile and optimize the 24-layer FastConformer encoder and 4-layer GQA decoder on M1, M2, M3, and M4 Pro / Max / Ultra Macs (see `docs/NOTES.md`).
- **Word timestamps and CTC alignment:** port the optional CTC alignment and word-boundary heads from `CohereLabs/cohere-transcribe-2.0-nano`.
- **More quantization modes:** Q8_0 or Q4_0 / Q4_K weight formats in `tools/convert.py` and matching Metal matmul kernels.
- **Additional backends:** CUDA, Vulkan, or CPU backends for Linux and Windows while keeping the Blood core portable.
- **Audio frontends:** stdin streaming (`-`) or VAD-guided live chunking without breaking the zero-network core binary.

## Before you open a PR

Make sure [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) is on your `PATH` (`export PATH="$HOME/.blood/bin:$PATH"`).

1. Type-check, run unit tests, and lint:
   ```sh
   blood check
   blood test src
   blood lint
   ```
2. Build the release binaries and run the full staged verification suite:
   ```sh
   ./tests/verify.sh
   ```
   You can also run individual stages (`m0` through `m5`):
   - `m0`: `blood check`, `blood test src`, `blood lint`
   - `m1`: build `./cohere_transcribe` and `./gate0_run`, `selfcheck`, `info`
   - `m2`: `tests/check_parity.py` (stage-by-stage tensor parity, multilingual FP16/Q4 WER, CLI, `serve`, >30s chunking, error handling)
   - `m3`: `tests/check_no_net.sh` (4-layer zero-network isolation)
   - `m4`: `demo/server.py --selftest` (local browser demo end-to-end test)
   - `m5`: `bench/run_bench.py --quick` (benchmark smoke test)
3. Add a test that fails before your fix and passes after it.

## Keep the CLI binary network-free

`cohere_transcribe` has zero network access at compile time and link time:

- Never add `.Net` to `src/package.blood` or `gate0/package.blood`.
- Keep `src/metal_bridge.m` and `src/metal_bridge.h` within the header allowlist checked by `tests/check_no_net.sh`.
- `bash tests/check_no_net.sh` must pass every check with `0` network symbols in `nm -u cohere_transcribe`.
- Keep all HTTP or browser-facing code outside the Blood binary (as in `demo/server.py`, which talks to `./cohere_transcribe serve` over local pipes).

## Benchmarks and hardware PRs

If your PR optimizes Metal kernels or adds measurements for another Apple Silicon chip:

- Run `python3 bench/run_bench.py` before and after on the same machine, on AC power.
- Paste your hardware (`chip`, RAM, macOS version), exact command, before/after wall times, RTFx, peak RSS, and `tests/check_parity.py` output in the PR description.
- State clearly what you did not test.
