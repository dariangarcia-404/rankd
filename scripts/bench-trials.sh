#!/usr/bin/env bash
# Repeated trials (README "Repeated trials"): each part runs once per seed
# (the seed varies the graph build, the PQ initialisation, the deleted ids,
# the drifted and inserted items), every run waits for an idle machine, and
# scripts/trials.py turns the runs into means with 95% confidence intervals.
#
# Parts: quantization memory deletes drift opq (index-bench); cold (vector
# file reads past the page cache); serve (rankd serve with f32, SQ8 and SQ8
# with --vectors on-disk: RSS, HTTP latency, in-process stages and
# retrieval recall); synthetic (1M vectors); inserts; inproc; http; wal;
# snapshots.
#
#   scripts/bench-trials.sh                # every part, seeds 1..5, ./artifacts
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
  # IDLE_CHECK=0 skips the wait (smoke tests of the script only: such
  # numbers are not fit to report).
  [[ ${IDLE_CHECK:-1} == 0 ]] && return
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

# Summed CPU% of every process except the benchmark itself (the server
# and the load generator included).
other_cpu() {
  ps -Ao pcpu=,comm= | awk '!/index-bench|loadgen|insert-bench|wal-bench|rankd|curl| ps$/ {s += $1} END {print int(s)}'
}

ADDR=127.0.0.1:${PORT:-8799}
SERVER_PID=
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=
  fi
}
trap stop_server EXIT

# Starts `rankd serve` with the given flags on $ADDR, logging to $1.
start_server() {
  local log=$1
  shift
  if curl -s -o /dev/null "http://$ADDR/"; then
    echo "something already listens on $ADDR; set PORT" >&2
    return 1
  fi
  NO_COLOR=1 ./target/release/rankd serve --artifacts "$ART" --addr "$ADDR" --io-threads 8 "$@" \
    >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    curl -sf "http://$ADDR/health" >/dev/null && return 0
    sleep 0.1
  done
  echo "server did not start; see $log" >&2
  return 1
}

rss_mb() {
  ps -o rss= -p "$SERVER_PID" | awk '{printf "%.2f", $1 / 1024}'
}

# macOS: the server's phys_footprint (what Activity Monitor shows), in MB.
footprint_mb() {
  footprint -p "$SERVER_PID" 2>/dev/null |
    awk '/phys_footprint:/ {v = $2; u = $3} END {if (u == "KB") v /= 1024; if (u == "GB") v *= 1024; printf "%.1f", v + 0}'
}

# The serving engine with f32 vectors, SQ8 codes beside them, and SQ8 with
# the f32 vectors in a file: server memory after start-up, HTTP open-loop
# latency, then the same configuration in-process (stage latencies on 1,
# 4 and 8 threads, vector-file reads, retrieval recall@200).
#
# macOS's allocator keeps large freed blocks (the start-up's build and
# decode buffers) cached and resident, which hides what a mode keeps, so
# memory is read twice: from a default start (RSS and phys_footprint), and
# from one with MallocLargeCache=0, which also serves the HTTP load.
serve_modes() {
  local seed=$1
  local vdir="$OUT/serve-vectors"
  mkdir -p "$vdir"
  for mode in f32 sq8 sq8-disk; do
    local flags=(--build-seed "$seed")
    local inproc=(--build-seed "$seed")
    case $mode in
      f32) flags+=(--quantization none) inproc+=(--quantization none) ;;
      sq8) flags+=(--quantization sq8) inproc+=(--quantization sq8) ;;
      sq8-disk)
        flags+=(--quantization sq8 --vectors on-disk --vector-dir "$vdir")
        inproc+=(--quantization sq8 --vector-dir "$vdir") ;;
    esac
    for cache in default off; do
      if [[ $cache == off ]]; then
        MallocLargeCache=0 start_server "$OUT/.serve.log" "${flags[@]}"
      else
        start_server "$OUT/.serve.log" "${flags[@]}"
      fi
      sleep 1
      echo "TRIAL section=server-memory mode=$mode large_cache=$cache rss_mb=$(rss_mb)" \
        "footprint_mb=$(footprint_mb)"
      [[ $cache == default ]] && stop_server
    done
    for qps in ${SERVE_QPS:-2000 4000 8000 16000}; do
      ./target/release/loadgen http --url "http://$ADDR" --qps "$qps" --duration 20 \
        --client-threads 4 --tag "mode=$mode"
    done
    echo "TRIAL section=server-memory-after mode=$mode large_cache=off rss_mb=$(rss_mb)" \
      "footprint_mb=$(footprint_mb)"
    curl -s "http://$ADDR/health"
    echo
    stop_server
    ./target/release/loadgen inproc --artifacts "$ART" --threads 1,4,8 --duration 10 \
      --recall-users 1000 --tag "mode=$mode" "${inproc[@]}"
  done
  rm -rf "$vdir"
}

# The HTTP table of README "HTTP, open loop" (bench.sh), without the
# overload rates.
http_rates() {
  for executor in inline pool; do
    start_server "$OUT/.http.log" --executor "$executor" --compute-threads 8
    local rates=${HTTP_QPS:-2000 8000 16000 32000 40000 44000}
    [[ $executor == pool ]] && rates=${HTTP_POOL_QPS:-8000 32000}
    for qps in $rates; do
      ./target/release/loadgen http --url "http://$ADDR" --qps "$qps" --duration 20 \
        --client-threads 4
    done
    stop_server
  done
}

# README "Snapshots": build, 5,000 inserts, 1,000 deletes, POST /snapshot,
# one more batch, SIGTERM (shutdown snapshot), restart from the file.
snapshot_rounds() {
  local seed=$1
  export RANKD_AUTH_TOKEN
  RANKD_AUTH_TOKEN=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
  local auth=(-H "Authorization: Bearer $RANKD_AUTH_TOKEN")
  python3 -c '
import json, random, sys
random.seed(int(sys.argv[1]))
print(json.dumps({"items": [{"embedding": [random.gauss(0, 1) for _ in range(64)],
                             "category": random.randrange(24)} for _ in range(1000)]}))' "$seed" \
    >"$OUT/.items.json"
  for mode in f32 sq8 sq8-disk; do
    local snap="$OUT/.catalog-$mode.snap"
    rm -f "$snap" "$snap.wal"
    local flags=(--snapshot "$snap" --snapshot-interval-s 0 --build-seed "$seed")
    case $mode in
      f32) flags+=(--quantization none) ;;
      sq8) flags+=(--quantization sq8) ;;
      sq8-disk) flags+=(--quantization sq8 --vectors on-disk) ;;
    esac
    start_server "$OUT/.snap-build.log" "${flags[@]}"
    for _ in 1 2 3 4 5; do
      curl -sf "${auth[@]}" "http://$ADDR/items" -d @"$OUT/.items.json" >/dev/null
      sleep 1
    done
    for id in $(seq 0 97 96999); do curl -sf "${auth[@]}" -X DELETE "http://$ADDR/items/$id" >/dev/null; done
    local saved
    saved=$(curl -sf "${auth[@]}" -X POST "http://$ADDR/snapshot")
    echo "POST /snapshot ($mode): $saved"
    curl -sf "${auth[@]}" "http://$ADDR/items" -d @"$OUT/.items.json" >/dev/null
    stop_server
    start_server "$OUT/.snap-load.log" "${flags[@]}"
    stop_server
    python3 - "$mode" "$saved" "$OUT/.snap-build.log" "$OUT/.snap-load.log" <<'PY'
import json, re, sys
mode, saved, build_log, load_log = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
def field(line, name):
    m = re.search(name + r"=([0-9.e+-]+)", line)
    return float(m.group(1)) if m else None
build = open(build_log).read().splitlines()
load = open(load_log).read().splitlines()
ready = [l for l in build if "engine ready" in l][0]
print(f"TRIAL section=snapshot mode={mode} step=build build_s={field(ready, 'index_build_s')}")
first = [l for l in build if "snapshot saved" in l and 'reason="start-up"' in l][0]
print(f"TRIAL section=snapshot mode={mode} step=startup-save seconds={field(first, 'seconds')} "
      f"bytes_mb={field(first, 'bytes') / 1e6:.2f}")
print(f"TRIAL section=snapshot mode={mode} step=post seconds={saved['seconds']:.4f} "
      f"bytes_mb={saved['bytes'] / 1e6:.2f}")
last = [l for l in build if "snapshot saved" in l and 'reason="shutdown"' in l][0]
print(f"TRIAL section=snapshot mode={mode} step=shutdown-save seconds={field(last, 'seconds')} "
      f"bytes_mb={field(last, 'bytes') / 1e6:.2f}")
ready = [l for l in load if "engine ready" in l][0]
print(f"TRIAL section=snapshot mode={mode} step=restart load_s={field(ready, 'load_s')}")
PY
    rm -f "$snap" "$snap.wal"
  done
  rm -f "$OUT/.items.json"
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
    if [[ ${IDLE_CHECK:-1} == 0 || ($o -lt $MAX_OTHER_CPU && $l -lt 20) ]]; then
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
COLD_MODES=${COLD_MODES:-sq8-disk2,sq8-disk2-cold,sq8-disk,sq8-disk-cold}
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
  # Warm and cold (F_NOCACHE, macOS) reads of the vector file.
  run "cold-s$seed" $IB --artifacts "$ART" --seed "$seed" --ef 64 --serving-ef 200 \
    --memory-modes "$COLD_MODES" --memory-dir "$OUT/cold-files"
  run "serve-s$seed" serve_modes "$seed"
  run "synthetic-s$seed" $IB --synthetic 1000000 --seed "$seed" \
    --quantization f32,sq8,pq32,pq16 --ef 32,64,128 --serving-ef 200,800
  run "inserts-s$seed" ./target/release/insert-bench --artifacts "$ART" --seed "$seed" \
    --rates 0,1000,2000,5000,max
  run "inproc-s$seed" ./target/release/loadgen inproc --artifacts "$ART" --build-seed "$seed" \
    --threads 1,4,8 --duration 10
  run "http-s$seed" http_rates
  run "wal-s$seed" ./target/release/wal-bench --artifacts "$ART" --dir target/wal-bench \
    --writers 1,4,16 --batch 1,10 --duration 5
  run "snapshots-s$seed" snapshot_rounds "$seed"
done
rm -rf "$OUT/memory-files" "$OUT/cold-files"

for part in quantization memory deletes drift opq cold serve synthetic inserts inproc http wal snapshots; do
  if compgen -G "$OUT/$part-s*.txt" >/dev/null; then
    python3 scripts/trials.py $(ls "$OUT"/"$part"-s*.txt | grep -v discarded) | tee "$OUT/$part-summary.txt"
  fi
done
echo "results in $OUT/"
