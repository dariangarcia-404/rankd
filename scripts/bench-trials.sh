#!/usr/bin/env bash
# Repeated trials of the quantisation, memory, delete, drift and OPQ benchmarks
# (README "Repeated trials"): each part runs once per seed (the seed varies
# the graph build, the PQ initialisation, the deleted ids and the drifted
# items), every run waits for an idle machine, and scripts/trials.py turns
# the runs into means with 95% confidence intervals.
#
#   scripts/bench-trials.sh                # seeds 1..5, ./artifacts
#   SEEDS="1 2 3 4 5 6 7" ONLY="deletes" scripts/bench-trials.sh
set -euo pipefail
cd "$(dirname "$0")/.."

ART=${ART:-artifacts}
OUT=${OUT:-bench-results/trials}
MAX_LOAD=${MAX_LOAD:-3}
MAX_OTHER_CPU=${MAX_OTHER_CPU:-150}
TRIES=${TRIES:-20}
SEEDS=${SEEDS:-1 2 3 4 5}
MEMORY_MODES=${MEMORY_MODES:-f32,sq8-resident,sq8-disk,sq8-disk2,sq8-codes,pq32-disk,pq16-codes}
mkdir -p "$OUT"

busy_llm() {
  ps -Ao pcpu=,comm= | awk '/llama|ollama/ {s += $1} END {print int(s)}'
}

wait_idle() {
  while true; do
    local load
    load=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$load" -v m="$MAX_LOAD" 'BEGIN {exit !(l < m)}' && [[ $(busy_llm) -lt 20 ]]; then
      return
    fi
    echo "waiting for an idle machine: load $load, llm cpu $(busy_llm)%" >&2
    sleep 30
  done
}

# Summed CPU% of every process except the benchmark itself.
other_cpu() {
  ps -Ao pcpu=,comm= | awk '!/index-bench|loadgen| ps$/ {s += $1} END {print int(s)}'
}

# Runs a part once the machine is idle, sampling the other processes'
# CPU use every 5 s meanwhile; if it ever reached $MAX_OTHER_CPU (or a local
# LLM server woke up), the output is kept as NAME.discarded-N.txt and the
# part is run again, up to $TRIES times. The 1-minute load average lags by
# about a minute, so it alone lets a part start into a burst of other work.
run() {
  local name=$1
  shift
  if [[ -n "${ONLY:-}" && " $ONLY " != *" ${name%-s*} "* ]]; then
    return
  fi
  local try
  for try in $(seq 1 "$TRIES"); do
    wait_idle
    local samples="$OUT/.$name.cpu"
    : >"$samples"
    (while true; do echo "$(other_cpu) $(busy_llm)" >>"$samples"; sleep 5; done) &
    local sampler=$!
    {
      echo "== $name (try $try)"
      echo "before: $(uptime)"
      "$@"
      echo "after: $(uptime)"
    } >"$OUT/$name.txt" 2>&1
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    local worst
    worst=$(awk '{if ($1 > o) o = $1; if ($2 > l) l = $2} END {print o + 0, l + 0}' "$samples")
    rm -f "$samples"
    echo "other cpu max / llm cpu max during the run: $worst" >>"$OUT/$name.txt"
    read -r o l <<<"$worst"
    if [[ $o -lt $MAX_OTHER_CPU && $l -lt 20 ]]; then
      echo "$name: kept (other cpu max $o%, llm $l%)"
      return
    fi
    mv "$OUT/$name.txt" "$OUT/$name.discarded-$try.txt"
    echo "$name: discarded, machine busy during the run (other cpu max $o%, llm $l%)"
  done
  echo "$name: gave up after $TRIES tries" >&2
}

{ uname -mrs; sysctl -n machdep.cpu.brand_string 2>/dev/null || true; git rev-parse --short HEAD; } \
  | tee "$OUT/machine.txt"
cargo build --release --quiet

IB=${IB:-./target/release/index-bench}
for seed in $SEEDS; do
  run "quantization-s$seed" $IB --artifacts "$ART" --seed "$seed" \
    --quantization f32,sq8,pq32,pq16 --ef 10,32,64,128,256 --serving-ef 200,300,400,600
  run "memory-s$seed" $IB --artifacts "$ART" --seed "$seed" --ef 16,32,64,128 \
    --serving-ef 200,300,400 --memory-modes "$MEMORY_MODES" --memory-dir "$OUT/memory-files"
  run "deletes-s$seed" $IB --artifacts "$ART" --seed "$seed" --ef 64 --serving-ef 200 \
    --delete-fractions 0.01,0.05,0.1,0.15,0.3,0.5
  run "drift-s$seed" $IB --artifacts "$ART" --seed "$seed" --quantization sq8,pq32,pq16 \
    --ef 64 --serving-ef 200 --drift 10000 --drift-mix 0,0.25,0.5,1
  # PQ against OPQ (PQ after a learned rotation) at the same code sizes.
  run "opq-s$seed" $IB --artifacts "$ART" --seed "$seed" --quantization pq16,opq16,pq32,opq32 \
    --ef 10,32,64,128,256 --serving-ef 200,400,600
done
rm -rf "$OUT/memory-files"

for part in quantization memory deletes drift opq; do
  if compgen -G "$OUT/$part-s*.txt" >/dev/null; then
    python3 scripts/trials.py $(ls "$OUT"/"$part"-s*.txt | grep -v discarded) | tee "$OUT/$part-summary.txt"
  fi
done
echo "results in $OUT/"
