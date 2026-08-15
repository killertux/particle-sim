#!/usr/bin/env bash
# Profile the bench example with macOS `sample` (no Xcode required), then fold
# with inferno's sample collapser and render a flamegraph SVG.
#
# Usage: profile_sample.sh <ticks> <config.toml> <sample_seconds> <out_prefix>
#   e.g. profile_sample.sh 600 perf.toml 12 perf
# Writes <out_prefix>-sample.txt (raw), <out_prefix>-folded.txt, <out_prefix>.svg
set -euo pipefail

TICKS=$1
CONFIG=$2
SECS=$3
OUT=$4
BENCH=${BENCH:-./target/release/examples/bench}
TOOLS=${TOOLS:-.tools/bin}

"$BENCH" "$TICKS" "$CONFIG" >"$OUT-bench.txt" 2>&1 &
BENCH_PID=$!

# Wait for the process to be sampled-ready (spawn + warmup is fast; 0.4s is
# plenty — sampling the warmup is harmless).
sleep 0.4
SAMPLE_PID=$(pgrep -f "examples/bench $TICKS" | head -1 || true)
if [ -z "$SAMPLE_PID" ]; then
    echo "bench process not found; output so far:" >&2
    cat "$OUT-bench.txt" >&2
    wait "$BENCH_PID" || true
    exit 1
fi

sample "$SAMPLE_PID" "$SECS" -mayDie -file "$OUT-sample.txt" >/dev/null 2>&1 || true
wait "$BENCH_PID" || true

"$TOOLS/inferno-collapse-sample" "$OUT-sample.txt" >"$OUT-folded.txt"
"$TOOLS/inferno-flamegraph" --title "$(basename "$CONFIG") $TICKS ticks (sample)" \
    "$OUT-folded.txt" >"$OUT.svg"
echo "wrote $OUT-sample.txt $OUT-folded.txt $OUT.svg"
