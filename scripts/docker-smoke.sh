#!/usr/bin/env bash
# Smoke test of the container image and the compose stack (CI's `docker` job).
#
#   scripts/docker-smoke.sh          # builds, runs, checks, tears down
#
# Checks: the image runs as non-root; the server reports healthy and answers
# /recommend; writes need the token; an inserted item survives a SIGTERM
# restart (final snapshot written inside the container); Prometheus scrapes
# the server; Grafana serves the provisioned dashboard. Needs docker with the
# compose plugin, curl and python3.
set -euo pipefail
cd "$(dirname "$0")/.."

tmp=$(mktemp -d)
token=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
# The compose file has no token (writes answer 403); the test adds one.
cat > "$tmp/override.yml" <<EOF
services:
  rankd:
    environment:
      RANKD_AUTH_TOKEN: "$token"
EOF
dc() { docker compose -f docker-compose.yml -f "$tmp/override.yml" "$@"; }
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then dc logs --no-color --tail 200 || true; fi
  dc down -v --remove-orphans >/dev/null 2>&1 || true
  rm -rf "$tmp"
  exit "$status"
}
trap cleanup EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
# wait_for <seconds> <description> <command...>
wait_for() {
  local limit=$1 what=$2; shift 2
  for _ in $(seq "$limit"); do
    if "$@" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  fail "timed out after ${limit}s waiting for $what"
}
healthy() { [ "$(docker inspect -f '{{.State.Health.Status}}' "$(dc ps -q rankd)")" = healthy ]; }
api=http://127.0.0.1:8080
ct="Content-Type: application/json"

dc build --quiet
user=$(docker image inspect rankd:local -f '{{.Config.User}}')
[ "$user" = "65532:65532" ] || fail "image user is '$user', expected 65532:65532"
echo "ok   image runs as $user"

dc up -d --quiet-pull
wait_for 90 "rankd healthy" healthy
echo "ok   container healthy (HEALTHCHECK runs rankd health)"

n=$(curl -sf "$api/recommend" -H "$ct" -d '{"user_id": 1, "k": 5}' | json 'len(d["items"])')
[ "$n" = 5 ] || fail "/recommend returned $n items"
items=$(curl -sf "$api/health" | json 'd["items"]')
echo "ok   /recommend returned 5 items from a catalog of $items"

emb=$(python3 -c "print([1.0] + [0.0] * 63)")
body="{\"items\": [{\"embedding\": $emb, \"category\": 3}]}"
code=$(curl -s -o /dev/null -w '%{http_code}' "$api/items" -H "$ct" -d "$body")
[ "$code" = 401 ] || fail "insert without a token answered $code, expected 401"
id=$(curl -sf "$api/items" -H "$ct" -H "Authorization: Bearer $token" -d "$body" | json 'd["ids"][0]')
after=$(curl -sf "$api/health" | json 'd["items"]')
[ "$after" = $((items + 1)) ] || fail "catalog has $after items after the insert, expected $((items + 1))"
echo "ok   insert needs the token (401 without); item $id added"

dc stop -t 30 rankd >/dev/null
dc logs --no-color rankd | grep -q "shutting down" || fail "no graceful shutdown in the logs"
dc start rankd >/dev/null
wait_for 90 "rankd healthy after restart" healthy
restored=$(curl -sf "$api/health" | json 'd["items"]')
[ "$restored" = "$after" ] || fail "catalog has $restored items after restart, expected $after"
echo "ok   SIGTERM restart kept the inserted item ($restored items)"
# Counters start at zero after the restart: serve one request to scrape.
curl -sf "$api/recommend" -H "$ct" -d '{"user_id": 2, "k": 5}' >/dev/null

up() {
  curl -sf 'http://127.0.0.1:9090/api/v1/query' --data-urlencode 'query=up{job="rankd"}' \
    | json 'd["data"]["result"][0]["value"][1]' | grep -qx 1
}
wait_for 60 "Prometheus to scrape rankd" up
req() {
  curl -sf 'http://127.0.0.1:9090/api/v1/query' --data-urlencode 'query=sum(rankd_requests_total)' \
    | json 'float(d["data"]["result"][0]["value"][1])' | grep -qv '^0'
}
wait_for 30 "rankd_requests_total in Prometheus" req
echo "ok   Prometheus scrapes rankd (up=1, rankd_requests_total present)"

wait_for 60 "Grafana" curl -sf http://127.0.0.1:3000/api/health
dash() {
  curl -sf 'http://127.0.0.1:3000/api/search?query=rankd' | json 'len(d)' | grep -qv '^0'
}
wait_for 30 "the provisioned dashboard" dash
uid=$(curl -sf 'http://127.0.0.1:3000/api/search?query=rankd' | json 'd[0]["uid"]')
panels=$(curl -sf "http://127.0.0.1:3000/api/dashboards/uid/$uid" \
  | json 'len(d["dashboard"]["panels"])')
echo "ok   Grafana serves the provisioned dashboard ($panels top-level panels)"
echo "docker smoke test passed"
