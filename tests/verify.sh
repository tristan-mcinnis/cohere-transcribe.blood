#!/usr/bin/env bash
# Staged verification runner for cohere-transcribe.blood.
# Usage: ./tests/verify.sh [m0|m1|m2|m3|m4|m5|all]
# Default (no argument) runs m4 (full build, parity, no-net, and demo selftest).
# Each stage runs all earlier stages first. Raw logs go to verify-output/.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.blood/bin:$PATH"

FP16="models/cohere-nano-fp16.ctb"
Q4="models/cohere-nano-q4.ctb"

run() {
  printf '\n$ %s\n' "$*"
  "$@" || { echo "FAILED: $*"; exit 1; }
}

m0() {
  run blood check
  run blood test src
  run blood lint
}

m1() {
  m0
  run blood build ct.main --release -o cohere_transcribe
  run blood build gate0.main --release -o gate0_run
  run ./cohere_transcribe selfcheck
  if [ -f "$FP16" ]; then
    run ./cohere_transcribe info "$FP16"
  fi
  if [ -f "$Q4" ]; then
    run ./cohere_transcribe info "$Q4"
  fi
}

m2() {
  m1
  run python3 tests/check_parity.py
}

m3() {
  m2
  run bash tests/check_no_net.sh
}

m4() {
  m3
  run python3 demo/server.py --selftest
}

m5() {
  m4
  run python3 bench/run_bench.py --quick
}

stage="${1:-m4}"
if [ "$stage" = "all" ]; then
  stage="m5"
fi

case "$stage" in
  m0|m1|m2|m3|m4|m5) ;;
  *)
    echo "usage: ./tests/verify.sh [m0|m1|m2|m3|m4|m5|all]"
    exit 2
    ;;
esac

mkdir -p verify-output
log="verify-output/${stage}-$(date -u +%Y%m%dT%H%M%SZ).log"
( "$stage" ) 2>&1 | tee "$log"
if [ "${PIPESTATUS[0]}" -eq 0 ]; then
  echo "PASS" | tee -a "$log"
else
  echo "FAIL" | tee -a "$log"
  exit 1
fi
