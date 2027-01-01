#!/usr/bin/env bash
# Offline / zero-network verification checks for cohere-transcribe.blood.
# Adapted from whisper.blood/tests/check_no_net.sh.
# Run from anywhere; requires a built ./cohere_transcribe (or BIN=...).
# Exit 1 on any failure.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.blood/bin:$PATH"

BIN="${BIN:-./cohere_transcribe}"
if [ -n "${MODEL:-}" ]; then
  M="$MODEL"
elif [ -f models/cohere-nano-fp16.ctb ]; then
  M=models/cohere-nano-fp16.ctb
else
  M=models/cohere-nano-q4.ctb
fi
WAV="${WAV:-tests/audio/en_us-1671__row_000110.wav}"
PROFILE='(version 1)(allow default)(deny network*)'
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fails=0
total=0
note() {
  total=$((total + 1))
  if [ "$1" -eq 0 ]; then
    echo "ok   $2"
  else
    echo "FAIL $2"
    fails=$((fails + 1))
  fi
}

# 1. Blood refuses network code without the .Net capability, and no manifest declares .Net.
if command -v blood >/dev/null 2>&1; then
  mkdir -p "$tmp/no_net"
  cat > "$tmp/no_net/package.blood" <<'EOF'
Package {
    name: "no_net"
    src: "."
    entry: "no_net.main"
    caps: [.Stdio]
}
EOF
  cat > "$tmp/no_net/main.blood" <<'EOF'
namespace no_net

pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Net } {
    let fd = std.sys.Net.socket(.V4, .Stream) catch { std.sys.IoError { .. } => return 1u8 }
    std.sys.Net.close_quiet(move fd)
    0u8
}
EOF
  want='cannot provide `std.sys.Net`: package does not declare capability `.Net`'
  out=$(cd "$tmp/no_net" && blood build no_net.main -o "$tmp/no_net_bin" 2>&1)
  code=$?
  echo "$out" | sed 's/^/     /' | head -3
  [ "$code" -ne 0 ] && echo "$out" | grep -qF "$want" && [ ! -e "$tmp/no_net_bin" ]
  note $? "1. Blood refuses std.sys.Net without .Net capability (exit $code)"
else
  note 1 "1. blood compiler not found on PATH"
fi

manifests=()
for mf in src/package.blood gate0/package.blood; do
  [ -f "$mf" ] && manifests+=("$mf")
done
if [ "${#manifests[@]}" -eq 0 ]; then
  note 1 "1. no package.blood manifest found"
elif grep -q '\.Net' "${manifests[@]}"; then
  note 1 "1. a package.blood manifest declares .Net"
else
  note 0 "1. no manifest declares .Net (${manifests[*]})"
fi

# 2. The Objective-C Metal bridge includes only Metal, Foundation, and standard non-network headers.
if [ -f src/metal_bridge.m ] && [ -f src/metal_bridge.h ]; then
  got=$(grep -hE '^[[:space:]]*#[[:space:]]*(include|import)' src/metal_bridge.m src/metal_bridge.h \
    | sed 's/^[[:space:]]*//' | LC_ALL=C sort -u)
  bad_inc=$(echo "$got" | grep -viE '^#(import <(Foundation/Foundation|Metal/Metal)\.h>|include ("metal_bridge\.h"|<(errno|fcntl|float|limits|math|stddef|stdint|stdio|stdlib|string|stdbool|sys/mman|sys/stat|unistd|mach/mach_time|time)\.h>))$' || true)
  if [ -n "$got" ] && [ -z "$bad_inc" ]; then
    note 0 "2. metal_bridge.{m,h} include only allowed non-network headers ($(echo "$got" | wc -l | tr -d ' ') unique lines)"
  else
    echo "$bad_inc" | sed 's/^/     unexpected: /'
    note 1 "2. metal_bridge.{m,h} contain unexpected or missing includes"
  fi
else
  note 1 "2. src/metal_bridge.m or src/metal_bridge.h missing"
fi

# 3. No network symbols in the compiled binary. Require _mmap (or _objc_msgSend) so an empty list cannot pass.
if [ -x "$BIN" ]; then
  syms=$(nm -u "$BIN")
  bad=$(echo "$syms" | grep -iE 'socket|connect|getaddrinfo|gethostbyname|inet_addr|sendto|recvfrom|nw_|CFNetwork|NSURL' || true)
  echo "$syms" | grep -qE '^(_mmap|_objc_msgSend)$' && [ -z "$bad" ]
  note $? "3. nm -u $BIN: $(echo "$syms" | wc -l | tr -d ' ') undefined symbols, none for the network${bad:+: $bad}"
else
  note 1 "3. compiled binary $BIN not found or not executable"
fi

# 4. Verify sandbox-exec blocks network and binary produces identical output inside and outside the sandbox.
probe=$(sandbox-exec -p "$PROFILE" /usr/bin/python3 -c "import socket; socket.socket().connect(('127.0.0.1', 9))" 2>&1 | tail -1)
echo "$probe" | grep -q 'Operation not permitted'
note $? "4. sandbox-exec blocks a local connect: $probe"

if [ -x "$BIN" ] && [ -f "$M" ] && [ -f "$WAV" ]; then
  "$BIN" transcribe "$M" "$WAV" > "$tmp/plain.txt" 2> "$tmp/plain.err"
  c1=$?
  sandbox-exec -p "$PROFILE" "$BIN" transcribe "$M" "$WAV" > "$tmp/box.txt" 2> "$tmp/box.err"
  c2=$?
  [ "$c1" -eq 0 ] && [ "$c2" -eq 0 ] && [ -s "$tmp/plain.txt" ] && cmp -s "$tmp/plain.txt" "$tmp/box.txt"
  note $? "4. $WAV: identical output in and out of sandbox (exit $c1 and $c2, $(wc -c < "$tmp/box.txt" | tr -d ' ') bytes)"
else
  note 1 "4. skipped live sandbox run (need executable $BIN, model $M, audio $WAV)"
fi

echo "$((total - fails)) of $total no-network checks passed"
[ "$fails" -eq 0 ]
