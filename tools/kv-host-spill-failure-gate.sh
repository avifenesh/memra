#!/usr/bin/env bash
# kv-host-spill-failure-gate.sh: the prefix-cache HOST TIER's failure paths must be LOUD and
# harmless (lane/kv-host-spill-20260830). Every failure path here is EXECUTED, not asserted
# in prose (the loud-failures-fail-quietly law), via the MEMRA_KV_HOST_FAULT diagnostic door
# (docs/FLAGS.md, "KV cache, prefix cache and memory tiers"). Six cells, each its own boot:
#
#   pool-full      MEMRA_KV_HOST_MB=1: a real entry cannot fit the 1 MiB tier, so the demote
#                  must refuse BY NAME, keep zero host entries, and leave serving untouched.
#                  Which named refusal fires depends on MEMRA_KV_HOST_TENANT_PCT (server
#                  default 50, `49d1d6f65`): below 100 the per-tenant share cap is checked
#                  BEFORE the D2H copy and the image alone exceeds the share, so the line is
#                  "demote evaporated at the tenant share cap before the D2H copy: N tokens,
#                  X MB (P% of B MB, ...); reclaim refused: the image alone exceeds the share
#                  (X MB > S MB); nothing evicted" (the reclaim suffix from `405466cf7`,
#                  memra#384) and prefix_host_tenant_rejects counts it; at exactly 100 the cap
#                  is disarmed and the insert-path whole-budget line fires after the copy:
#                  "skip demote: entry X MB > host budget B MB". The gate asserts the one the
#                  effective cap produces, with its bytes and budget, and prints which. Until
#                  day 21 of lane/spill-c-20260919 it matched only the insert-path line, which
#                  was green only with MEMRA_KV_HOST_TENANT_PCT=100 set out of band
#                  (research/spill-d-20260919/DAY8-CELLS.md).
#   digest-mismatch MEMRA_KV_HOST_VERIFY=1 MEMRA_KV_HOST_FAULT=flip-demote: one demoted K
#                  byte is flipped AFTER the demote digest is recorded, so the promote must
#                  print "[prefix-host] VERIFY FAILED", drop the host entry, and serve the
#                  request cold with the SAME bytes as the reference cell.
#   digest-draft, digest-hidden, digest-logits (lane/spill-c-20260919 day 53, verify digest
#                  v3): MEMRA_KV_HOST_FAULT=flip-demote-{draft,hidden,logits} flips one byte of
#                  the host copy's draft K plane, boundary hidden row or logits after the demote
#                  digest, and the promote must print VERIFY FAILED as in digest-mismatch; with
#                  MEMRA_SERVE_SPEC=0 (plain entries: no draft plane, no hidden row) the draft
#                  and hidden cells must flip nothing and promote with verify ok.
#   alloc-refusal  MEMRA_KV_HOST_FAULT=alloc-fail: every pinned alloc reports failure, so the
#                  first demote must print "[prefix-host] TIER DISABLED" (latched off, no
#                  pageable fallback), count prefix_host_rejected_allocs, complete zero
#                  demotions, and leave serving untouched.
#
# HARMLESSNESS ORACLE: cell 1 (pool-full) doubles as the byte reference; its r3 is a cold
# re-prime of P_A+EXT, and cells 2 and 3 must reproduce those bytes exactly (greedy is the
# instrument; same binary, same model, cross-boot determinism as in the other cache gates).
#
# usage: kv-host-spill-failure-gate.sh <model.gguf> <server_bin> <evidence_dir>
# env:   MEMRA_HOSTGATE_CACHE_MB (default: sized) device prefix budget; must hold ONE seed
#                                                entry but not two, or no demote ever fires.
#                                                Unset, a sizing boot caches P_A once and the
#                                                budget is 1.5x that entry, as in
#                                                kv-host-spill-identity-gate.sh
#        MEMRA_HOSTGATE_HOST_MB  (default 8192)  host budget for the fault cells
#        MEMRA_KV_HOST_TENANT_PCT (server default 50) selects the pool-full refusal arm asserted
# Boots its own servers one cell at a time (flock ${MEMRA_GPU_LOCK:-$HOME/.local/state/memra-5090.lock}).
# Exit 0 = every assertion held. Evidence: <evidence_dir>/<cell>-r{1..3}.json + logs.
set -euo pipefail
# Optional proof argument precedes the unchanged MODEL BIN EV positional contract.
LOCK_FD=""
LOCK_OWNER=internal-canonical
if [[ ${1:-} == --external-lock ]]; then
    [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "REFUSED: inherited lock FD required" >&2; exit 2; }
    LOCK_FD=$2
    LOCK_OWNER=collector
    shift 2
fi
[[ $# == 3 ]] || { echo "REFUSED: expected MODEL BIN EV" >&2; exit 2; }
MODEL=$1
BIN=$2
EV=$3
GPU_LOCK=${MEMRA_GPU_LOCK:-$HOME/.local/state/memra-5090.lock}
PORT=${MEMRA_GATE_PORT:-18119}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/port-guard.sh" ] || {
    echo "kv-host-spill-failure-gate: FAIL, $HERE/port-guard.sh missing; refusing to bind unguarded" >&2
    exit 1
}
. "$HERE/port-guard.sh"
case "$GPU_LOCK" in
    "$HOME/.local/state/memra-5090.lock"|"$HOME/.local/state/memra-gpu.lock") ;;
    *) echo "REFUSED: noncanonical GPU lock" >&2; exit 2 ;;
esac
# One owner across ALL boots, requests, probes and teardown, never per-server locks.
if [[ $LOCK_OWNER == internal-canonical ]]; then
    exec 9>"$GPU_LOCK"
    LOCK_FD=9
    flock -n "$LOCK_FD" || { echo "REFUSED: canonical GPU lock busy" >&2; exit 2; }
fi
# Verify before making a receipt directory or launching/killing any process.
LOCK_PROOF=$(python3 "$HERE/tier-lock-proof.py" --fd "$LOCK_FD" --lock "$GPU_LOCK" --owner "$LOCK_OWNER")
mkdir -p "$EV"
printf '%s\n' "$LOCK_PROOF" > "$EV/LOCK.json"
SERVER_PID=""
CACHE_MB=${MEMRA_HOSTGATE_CACHE_MB:-}
HOST_MB=${MEMRA_HOSTGATE_HOST_MB:-8192}
# The effective per-tenant share cap, mirroring the server's parse (integer 1..=100, else 50 loudly).
TENANT_PCT=${MEMRA_KV_HOST_TENANT_PCT:-50}
[[ $TENANT_PCT =~ ^[0-9]+$ ]] && [ "$TENANT_PCT" -ge 1 ] && [ "$TENANT_PCT" -le 100 ] || TENANT_PCT=50

boot() { # $1 extra-env-string  $2 log
    memra_port_guard kv-host-spill-failure-gate "$PORT" MEMRA_GATE_PORT || return 1
    if curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
        echo "port $PORT already serving, refusing to boot over it"
        return 1
    fi
    # shellcheck disable=SC2086
    env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
        MEMRA_COMPAT=openai "MEMRA_MODELS=gate=$MODEL" \
        "MEMRA_ADDR=127.0.0.1:$PORT" MEMRA_CTX=8192 MEMRA_MAX_SESSIONS=4 \
        "MEMRA_PREFIX_CACHE_MB=$CACHE_MB" $1 "$BIN" >"$2" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        if curl -s --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
            return 0
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || {
            echo "server died during boot:"
            tail -20 "$2"
            return 1
        }
        sleep 2
    done
    echo "server never became ready"
    return 1
}
stop() {
    # Only the server this script spawned. Keep it in the collector's process
    # group (no setsid/daemonization); collector timeout kills that entire group.
    [[ -n $SERVER_PID ]] || return 0
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}
trap stop EXIT

# Same fixtures as kv-host-spill-identity-gate.sh: two disjoint long prompts + an extension.
P_A="You are indexing the survey logs of a coastal tide-gauge network. For each of the twelve \
stations, ordered north to south, report the gauge type, the datum epoch, the sampling \
interval in minutes, the last calibration date, the responsible technician role, and the \
anomaly that would force an out-of-cycle calibration. Be systematic and terse; do not skip \
a station. After the twelve stations, add a short paragraph on network-wide drift checks."
P_B="Draft the commissioning checklist for a small hydroelectric turbine hall. Cover, in \
order: penstock inspection, wicket-gate travel, governor response, generator insulation, \
thrust-bearing temperature rise, cooling-water flow, overspeed trip, and grid-synchronization \
tests. For each item name the instrument used, the acceptance threshold, the sign-off role, \
and the failure symptom that would halt commissioning. Be systematic and terse throughout."
EXT=" Finally, state which single item most often fails first and why."

req() { # $1 prompt $2 out-json
    python3 - "$PORT" "$1" "$2" <<'PY'
import json, sys, urllib.request
port, prompt, out = sys.argv[1], sys.argv[2], sys.argv[3]
body = {"model": "gate", "prompt": prompt, "max_tokens": 48, "temperature": 0}
r = urllib.request.urlopen(
    urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    ),
    timeout=600,
)
json.dump(json.load(r), open(out, "w"), indent=1)
PY
}
scrape_metrics() { # $1 out-json
    python3 - "$PORT" "$1" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
r = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30)
json.dump(json.load(r), open(out, "w"), indent=1)
PY
}

FAILS=0
chk() { # NAME CMD...: run CMD under `if` so set -e never fires on an asserted failure
    local name=$1
    shift
    if "$@"; then echo "  ok: $name"; else
        echo "  FAIL: $name"
        FAILS=$((FAILS + 1))
    fi
}
absent() { ! grep -q "$1" "$2"; }
# The two named pool-full refusals, each with its bytes and its budget (see the header).
poolfull_refusal_whole_budget() { # $1 log
    grep -qE '\[prefix-host\] skip demote: entry [0-9]+\.[0-9]MB > host budget [0-9]+MB$' "$1"
}
poolfull_refusal_share_cap() { # $1 log
    grep -qE '\[prefix-host\] demote evaporated at the tenant share cap before the D2H copy: [0-9]+ tokens, [0-9]+\.[0-9]MB \([0-9]+% of [0-9]+MB, MEMRA_KV_HOST_TENANT_PCT; model gate\); reclaim refused: the image alone exceeds the share \([0-9]+\.[0-9]MB > [0-9]+MB\); nothing evicted$' "$1"
}
jqpy() { # $1 file $2 python-expr over loaded json `r`
    python3 -c "
import json, sys
r = json.load(open('$1'))
sys.exit(0 if ($2) else 1)"
}
text_eq() { # $1 file $2 file
    python3 -c "
import json, sys
a = json.load(open('$1'))['choices'][0]['text']
b = json.load(open('$2'))['choices'][0]['text']
sys.exit(0 if a == b else 1)"
}
run_cell() { # $1 cell-name: r1 seeds, r2 forces the eviction/demote, r3 probes P_A+EXT
    req "$P_A" "$EV/$1-r1.json"
    req "$P_B" "$EV/$1-r2.json"
    req "$P_A$EXT" "$EV/$1-r3.json"
    scrape_metrics "$EV/$1-metrics.json"
}

if [ -z "$CACHE_MB" ]; then
    # One boot with room for both entries and no host tier: P_A's entry size sets a budget that
    # holds one entry and not two (the capture cut and per-token state differ by model and route).
    CACHE_MB=4096
    echo "== sizing boot (MEMRA_PREFIX_CACHE_MB=$CACHE_MB) =="
    boot "" "$EV/size-server.log" || exit 1
    req "$P_A" "$EV/size-r1.json"
    stop
    ENTRY_MB=$(grep -a -m1 -o -E '\[prefix-cache\] insert \([^)]*\): [0-9]+ tokens, [0-9.]+MB' "$EV/size-server.log" \
        | grep -o -E '[0-9.]+MB$' | tr -d 'MB')
    if [ -z "$ENTRY_MB" ]; then
        echo "  FAIL: the sizing boot cached no entry for P_A"
        exit 1
    fi
    CACHE_MB=$(python3 -c 'import math, sys; print(math.ceil(float(sys.argv[1]) * 1.5))' "$ENTRY_MB")
    echo "  sized: one entry is ${ENTRY_MB}MB, so MEMRA_PREFIX_CACHE_MB=$CACHE_MB holds one and not two"
fi

echo "== cell 1: POOL-FULL (MEMRA_KV_HOST_MB=1, no real entry fits) =="
boot "MEMRA_KV_HOST_MB=1" "$EV/poolfull-server.log"
run_cell poolfull
stop
chk "device budget forced an eviction (the failure path's trigger)" \
    grep -q "\[prefix-cache\] evict" "$EV/poolfull-server.log"
if [ "$TENANT_PCT" -ge 100 ]; then
    echo "  pool-full refusal arm: whole host budget (MEMRA_KV_HOST_TENANT_PCT=100 disarms the share cap; insert-path skip demote after the copy)"
    chk "pool-full refusal is LOUD and named (skip demote: entry X MB > host budget B MB)" \
        poolfull_refusal_whole_budget "$EV/poolfull-server.log"
else
    echo "  pool-full refusal arm: tenant share cap ${TENANT_PCT}% (server default 50; pre-copy evaporation, the image alone exceeds the share)"
    chk "pool-full refusal is LOUD and named (demote evaporated at the tenant share cap before the D2H copy: N tokens, X MB (P% of B MB); the image alone exceeds the share (X MB > S MB))" \
        poolfull_refusal_share_cap "$EV/poolfull-server.log"
    chk "the refusal counted (prefix_host_tenant_rejects >= 1)" \
        jqpy "$EV/poolfull-metrics.json" "r['prefix_host_tenant_rejects'] >= 1"
fi
chk "nothing entered the tier" \
    jqpy "$EV/poolfull-metrics.json" \
    "r['prefix_host_entries'] == 0 and r['prefix_host_demotions'] == 0 and r['prefix_host_promotions'] == 0"
chk "r3 still serves (cold re-prime, zero cached)" \
    jqpy "$EV/poolfull-r3.json" \
    "r['usage']['prompt_tokens_details']['cached_tokens'] == 0 and len(r['choices'][0]['text']) > 0"

echo "== cell 2: DIGEST MISMATCH (verify on + MEMRA_KV_HOST_FAULT=flip-demote) =="
boot "MEMRA_KV_HOST_MB=$HOST_MB MEMRA_KV_HOST_VERIFY=1 MEMRA_KV_HOST_FAULT=flip-demote" \
    "$EV/digest-server.log"
run_cell digest
stop
chk "the fault door announced the injected corruption" \
    grep -q "\[prefix-host\] FAULT: flipped one demoted K byte" "$EV/digest-server.log"
chk "the corrupted entry DEMOTED (the mismatch needs a resident entry)" \
    grep -q "\[prefix-host\] demote:" "$EV/digest-server.log"
chk "the promote caught it: VERIFY FAILED, loud and named" \
    grep -q "\[prefix-host\] VERIFY FAILED" "$EV/digest-server.log"
chk "no successful promote happened" \
    absent "\[prefix-host\] promote:" "$EV/digest-server.log"
chk "metrics: zero promotions after the refusal" \
    jqpy "$EV/digest-metrics.json" "r['prefix_host_promotions'] == 0"
chk "r3 served the COLD path with reference bytes (corruption never reached a customer)" \
    text_eq "$EV/digest-r3.json" "$EV/poolfull-r3.json"

# Verify digest v3 (lane/spill-c-20260919 day 53, DAY53.md): the verify digest covers every plane
# a round trip carries, not only the trunk. One boot per plane, each flipping one byte of the host
# copy after the demote digest was recorded. Spec-served entries (the default boot publishes
# `insert (spec-boundary)` entries carrying a draft plane and a hidden row) must fail the promote
# like cell 2; plain-published entries (MEMRA_SERVE_SPEC=0) carry neither, so the draft and hidden
# faults must flip nothing: no FAULT line, `verify ok`, a real promote.
SPEC_MODE=1
[ "${MEMRA_SERVE_SPEC:-}" = 0 ] && SPEC_MODE=0
for plane in draft hidden logits; do
    case $plane in draft) what="draft K" ;; *) what=$plane ;; esac
    echo "== cell digest-$plane: verify on + MEMRA_KV_HOST_FAULT=flip-demote-$plane (spec mode $SPEC_MODE) =="
    boot "MEMRA_KV_HOST_MB=$HOST_MB MEMRA_KV_HOST_VERIFY=1 MEMRA_KV_HOST_FAULT=flip-demote-$plane" \
        "$EV/digest-$plane-server.log"
    run_cell "digest-$plane"
    stop
    log=$EV/digest-$plane-server.log
    chk "digest-$plane: the entry DEMOTED" grep -q "\[prefix-host\] demote:" "$log"
    if [ "$SPEC_MODE" = 1 ]; then
        chk "digest-$plane: the default boot published spec entries (the plane exists)" \
            grep -q "\[prefix-cache\] insert (spec-boundary)" "$log"
    fi
    if [ "$SPEC_MODE" = 1 ] || [ "$plane" = logits ]; then
        chk "digest-$plane: the fault door announced the injected corruption" \
            grep -q "\[prefix-host\] FAULT: flipped one demoted $what byte" "$log"
        chk "digest-$plane: the promote caught it: VERIFY FAILED, loud and named" \
            grep -q "\[prefix-host\] VERIFY FAILED: promoted digest" "$log"
        chk "digest-$plane: no successful promote happened" \
            absent "\[prefix-host\] promote:" "$log"
        chk "digest-$plane: metrics: zero promotions after the refusal" \
            jqpy "$EV/digest-$plane-metrics.json" "r['prefix_host_promotions'] == 0"
    else
        why="plain entries carry no $what plane"
        chk "digest-$plane: $why: nothing flipped" \
            absent "\[prefix-host\] FAULT:" "$log"
        chk "digest-$plane: $why: verify ok, the fault touched nothing else" \
            grep -q "\[prefix-host\] verify ok" "$log"
        chk "digest-$plane: $why: a real promote" \
            grep -q "\[prefix-host\] promote:" "$log"
    fi
    chk "digest-$plane: r3 served reference bytes" \
        text_eq "$EV/digest-$plane-r3.json" "$EV/poolfull-r3.json"
done

echo "== cell 3: PINNED-ALLOC REFUSAL (MEMRA_KV_HOST_FAULT=alloc-fail) =="
boot "MEMRA_KV_HOST_MB=$HOST_MB MEMRA_KV_HOST_FAULT=alloc-fail" "$EV/alloc-server.log"
run_cell alloc
stop
chk "the tier LATCHED OFF loudly on the first alloc failure" \
    grep -q "\[prefix-host\] TIER DISABLED" "$EV/alloc-server.log"
chk "the refusal counted" \
    jqpy "$EV/alloc-metrics.json" "r['prefix_host_rejected_allocs'] >= 1"
chk "no silent pageable fallback: zero demotions completed" \
    jqpy "$EV/alloc-metrics.json" \
    "r['prefix_host_demotions'] == 0 and r['prefix_host_entries'] == 0"
chk "r3 served the cold path with reference bytes" \
    text_eq "$EV/alloc-r3.json" "$EV/poolfull-r3.json"

if [ "$FAILS" -eq 0 ]; then
    echo "KV-HOST-SPILL FAILURE GATE: ALL GREEN"
else
    echo "KV-HOST-SPILL FAILURE GATE: $FAILS FAILURE(S)"
    exit 1
fi
