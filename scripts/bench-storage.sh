#!/usr/bin/env bash
# Benchmarks for compressed embeddings, deletes, snapshots, the stage
# ablation, the write-ahead log and codebook drift (README sections
# "Compressed embeddings", "Deletes", "Snapshots", "What each stage buys",
# "Write-ahead log" and "Codebook drift").
#
#   scripts/bench-storage.sh               # uses ./artifacts, writes ./bench-results/storage
#   ART=artifacts OUT=bench-results/storage scripts/bench-storage.sh
#
# Each section waits until the machine is idle (1-minute load average below
# $MAX_LOAD and no local LLM server using CPU) and records `uptime` before
# and after it. Needs artifacts/truth.safetensors for the ablation
# (python -m rankd_train.truth --artifacts artifacts).
set -euo pipefail
cd "$(dirname "$0")/.."

ART=${ART:-artifacts}
OUT=${OUT:-bench-results/storage}
MAX_LOAD=${MAX_LOAD:-3}
ADDR=127.0.0.1:${PORT:-8797}
SYNTHETIC=${SYNTHETIC:-1000000}
mkdir -p "$OUT"

busy_llm() {
  # Summed CPU% of local LLM runners (ollama / llama.cpp server).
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

section() {
  local name=$1
  shift
  # ONLY="snapshots ablation" runs just those sections.
  if [[ -n "${ONLY:-}" && " $ONLY " != *" $name "* ]]; then
    return
  fi
  wait_idle
  {
    echo "== $name"
    echo "before: $(uptime)"
    "$@"
    echo "after: $(uptime)"
  } 2>&1 | tee "$OUT/$name.txt"
}

{ uname -mrs; sysctl -n machdep.cpu.brand_string 2>/dev/null || true; git rev-parse --short HEAD; } \
  | tee "$OUT/machine.txt"
cargo build --release --quiet

# Optional: an index-bench binary built from an earlier commit, to check
# that the f32 search path did not get slower (same arguments, back to back).
if [[ -n "${BASE_INDEX_BENCH:-}" ]]; then
  section f32-before "$BASE_INDEX_BENCH" --artifacts "$ART" --ef 10,32,64,128 --serving-ef 200,400
  section f32-after ./target/release/index-bench --artifacts "$ART" --ef 10,32,64,128 --serving-ef 200,400
fi

section quantization ./target/release/index-bench --artifacts "$ART" \
  --quantization f32,sq8,pq32,pq16 --ef 10,16,32,64,128,256 --serving-ef 200,300,400,600,800

section quantization-synthetic ./target/release/index-bench --synthetic "$SYNTHETIC" \
  --quantization f32,sq8,pq32,pq16 --ef 16,32,64,128,256 --serving-ef 200,400,800

inproc_quantization() {
  for q in none sq8 pq32; do
    ./target/release/loadgen inproc --artifacts "$ART" --threads 1 --duration 10 --quantization "$q"
  done
}
section inproc-quantization inproc_quantization

section deletes ./target/release/index-bench --artifacts "$ART" --ef 64 --serving-ef 200 \
  --delete-fractions 0.01,0.1,0.3,0.5

snapshot_round() {
  local q=$1
  # The write routes need a bearer token; a fresh random one per run.
  export RANKD_AUTH_TOKEN
  RANKD_AUTH_TOKEN=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
  local auth=(-H "Authorization: Bearer $RANKD_AUTH_TOKEN")
  local snap="$OUT/catalog-$q.snap"
  rm -f "$snap"
  if curl -s -o /dev/null "http://$ADDR/"; then
    echo "something already listens on $ADDR; set PORT" >&2
    return 1
  fi
  for run in build load; do
    NO_COLOR=1 ./target/release/rankd serve --artifacts "$ART" --addr "$ADDR" --snapshot "$snap" \
      --quantization "$q" --snapshot-interval-s 0 >"$OUT/serve-$q-$run.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 200); do
      curl -sf "http://$ADDR/health" >/dev/null && break
      sleep 0.1
    done
    if [[ $run == build ]]; then
      # 5,000 inserted items and 1,000 deletes, then a timed explicit save.
      python3 -c '
import json, random
random.seed(7)
print(json.dumps({"items": [{"embedding": [random.gauss(0, 1) for _ in range(64)],
                             "category": random.randrange(24)} for _ in range(1000)]}))' >"$OUT/items.json"
      for _ in 1 2 3 4 5; do
        curl -sf "${auth[@]}" "http://$ADDR/items" -d @"$OUT/items.json" >/dev/null
        sleep 1
      done
      for id in $(seq 0 97 96999); do curl -sf "${auth[@]}" -X DELETE "http://$ADDR/items/$id" >/dev/null; done
      echo "POST /snapshot ($q): $(curl -sf "${auth[@]}" -X POST "http://$ADDR/snapshot")"
      # One more change, so that shutdown (SIGTERM) writes a final snapshot.
      curl -sf "${auth[@]}" "http://$ADDR/items" -d @"$OUT/items.json" >/dev/null
    fi
    echo "$q $run: $(grep -o 'engine ready.*' "$OUT/serve-$q-$run.log")"
    echo "$q $run health: $(curl -sf "http://$ADDR/health")"
    kill "$pid"
    wait "$pid" 2>/dev/null || true
    echo "$q $run snapshot log:"
    grep 'snapshot saved' "$OUT/serve-$q-$run.log" || true
  done
  ls -l "$snap"
  rm -f "$snap"
}
snapshots() {
  snapshot_round none
  snapshot_round sq8
}
section snapshots snapshots

section ablation ./target/release/ablation --artifacts "$ART" --users 2000

# Insert latency and throughput per write-ahead log fsync policy; the log
# lives under target/ (the internal SSD here).
section wal ./target/release/wal-bench --artifacts "$ART" --dir target/wal-bench \
  --writers 1,4,16 --batch 1,10 --duration 5

# Drifted inserts: recall with the build-time codebook, retrained, and f32.
section drift ./target/release/index-bench --artifacts "$ART" --quantization sq8,pq32,pq16 \
  --ef 64 --serving-ef 200 --drift 10000 --drift-mix 0,0.25,0.5,1

echo "results in $OUT/"
