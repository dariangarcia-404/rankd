#!/usr/bin/env bash
# Reproduces every number in the README's Results section (except criterion).
#
#   scripts/bench.sh                 # uses ./artifacts, writes ./bench-results
#   ART=artifacts OUT=bench-results QPS="2000 5000" scripts/bench.sh
#
# Expects trained artifacts (python -m rankd_train.train --out artifacts).
# Set GEOMETRY=1 to also retrain without the embedding-centering penalty and
# compare index recall (needs the Python environment; about a minute).
set -euo pipefail
cd "$(dirname "$0")/.."

ART=${ART:-artifacts}
OUT=${OUT:-bench-results}
QPS=${QPS:-"2000 8000 16000 32000 48000 64000"}
PY=${PY:-python}
ADDR=127.0.0.1:${PORT:-8787}
mkdir -p "$OUT"

echo "== machine" | tee "$OUT/machine.txt"
{ uname -mrs; sysctl -n machdep.cpu.brand_string 2>/dev/null || true; uptime; } | tee -a "$OUT/machine.txt"

cargo build --release --quiet

echo "== parity"
./target/release/rankd parity --artifacts "$ART" | tee "$OUT/parity.txt"

echo "== index"
./target/release/index-bench --artifacts "$ART" --serial-build --m-sweep 8,16,32 | tee "$OUT/index.txt"

echo "== index connectivity"
./target/release/index-bench --artifacts "$ART" --diagnose | tee "$OUT/connectivity.txt"

echo "== online inserts"
./target/release/insert-bench --artifacts "$ART" --rates 0,1000,2000,5000,max | tee "$OUT/inserts.txt"

echo "== in-process pipeline"
./target/release/loadgen inproc --artifacts "$ART" --threads 1,4,8 --duration 10 | tee "$OUT/inproc.txt"

echo "== diversity"
./target/release/rankd diversity --artifacts "$ART" 2>/dev/null | tee "$OUT/diversity.txt"

serve_and_load() {
  local executor=$1
  ./target/release/rankd serve --artifacts "$ART" --addr "$ADDR" --executor "$executor" \
    --io-threads 8 --compute-threads 8 >"$OUT/server-$executor.log" 2>&1 &
  local pid=$!
  trap 'kill $pid 2>/dev/null || true' RETURN
  for _ in $(seq 1 100); do
    curl -sf "http://$ADDR/health" >/dev/null && break
    sleep 0.2
  done
  for qps in $QPS; do
    echo "== http executor=$executor qps=$qps"
    ./target/release/loadgen http --url "http://$ADDR" --qps "$qps" --duration 20 --client-threads 4 \
      | tee "$OUT/http-$executor-$qps.txt"
  done
  curl -s "http://$ADDR/metrics" >"$OUT/metrics-$executor.txt"
  kill $pid
  wait $pid 2>/dev/null || true
}
serve_and_load inline
serve_and_load pool

if [[ "${GEOMETRY:-0}" == "1" ]]; then
  echo "== embedding geometry: retrain without centering penalty"
  (cd train && $PY -m rankd_train.train --out "../$ART-nocenter" --center-weight 0 --no-item-bias) \
    | tee "$OUT/train-nocenter.txt"
  ./target/release/index-bench --artifacts "$ART-nocenter" --ef 64,256,1024 --serving-ef 200,1000 \
    | tee "$OUT/index-nocenter.txt"
fi
echo "results in $OUT/"
