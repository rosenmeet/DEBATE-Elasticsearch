#!/usr/bin/env bash
set -euo pipefail

BASE_URL="http://localhost:8000"
PASS=0
FAIL=0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

header() { echo; echo "──────────────────────────────────────────"; echo "  $1"; echo "──────────────────────────────────────────"; }

pass() { echo "✓ $1"; PASS=$((PASS + 1)); }
fail() { echo "✗ $1"; FAIL=$((FAIL + 1)); }

check_status() {
    local label="$1" expected="$2" actual="$3"
    if [[ "$actual" == "$expected" ]]; then
        pass "$label (HTTP $actual)"
    else
        fail "$label — expected HTTP $expected, got HTTP $actual"
    fi
}

# ---------------------------------------------------------------------------
# 1. GET /health
# ---------------------------------------------------------------------------

header "GET /health"

HEALTH_RESP=$(curl -s -w "\n%{http_code}" "$BASE_URL/health")
HEALTH_BODY=$(echo "$HEALTH_RESP" | head -n -1)
HEALTH_CODE=$(echo "$HEALTH_RESP" | tail -n 1)

check_status "/health" "200" "$HEALTH_CODE"

STATUS=$(echo "$HEALTH_BODY" | jq -r '.status // empty' 2>/dev/null)
if [[ "$STATUS" == "ok" ]]; then
    pass "status == \"ok\""
else
    fail "status field — expected \"ok\", got \"$STATUS\""
fi

echo "$HEALTH_BODY" | jq .

# ---------------------------------------------------------------------------
# 2. GET /arguments?topic=democracy
# ---------------------------------------------------------------------------

header "GET /arguments?topic=democracy"

ARGS_RESP=$(curl -s -w "\n%{http_code}" "$BASE_URL/arguments?topic=democracy")
ARGS_BODY=$(echo "$ARGS_RESP" | head -n -1)
ARGS_CODE=$(echo "$ARGS_RESP" | tail -n 1)

check_status "/arguments" "200" "$ARGS_CODE"

TOPIC=$(echo "$ARGS_BODY" | jq -r '.topic // empty' 2>/dev/null)
COUNT=$(echo "$ARGS_BODY" | jq -r '.count // empty' 2>/dev/null)

if [[ "$TOPIC" == "democracy" ]]; then
    pass "topic == \"democracy\""
else
    fail "topic field — expected \"democracy\", got \"$TOPIC\""
fi

if [[ -n "$COUNT" ]]; then
    pass "count present ($COUNT arguments)"
else
    fail "count field missing"
fi

echo "$ARGS_BODY" | jq '{topic, count, first_argument: .arguments[0]}'

# ---------------------------------------------------------------------------
# 3. POST /similarity-search
# ---------------------------------------------------------------------------

header "POST /similarity-search"

SIM_RESP=$(curl -s -w "\n%{http_code}" \
    -X POST "$BASE_URL/similarity-search" \
    -H "Content-Type: application/json" \
    -d '{"argument": "government should be democratic", "top_n": 3}')
SIM_BODY=$(echo "$SIM_RESP" | head -n -1)
SIM_CODE=$(echo "$SIM_RESP" | tail -n 1)

check_status "/similarity-search" "200" "$SIM_CODE"

QUERY_ARG=$(echo "$SIM_BODY" | jq -r '.query_argument // empty' 2>/dev/null)
SIM_COUNT=$(echo "$SIM_BODY" | jq -r '.count // empty' 2>/dev/null)

if [[ -n "$QUERY_ARG" ]]; then
    pass "query_argument present"
else
    fail "query_argument field missing"
fi

if [[ -n "$SIM_COUNT" ]]; then
    pass "count present ($SIM_COUNT results)"
else
    fail "count field missing"
fi

echo "$SIM_BODY" | jq '{query_argument, count, results: .similar_arguments}'

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

echo
echo "══════════════════════════════════════════"
echo "  Results: $PASS passed, $FAIL failed"
echo "══════════════════════════════════════════"
echo

[[ $FAIL -eq 0 ]]
