#!/usr/bin/env bash
# fast-gate — change-scoped regression gate for the dev loop BETWEEN full-battery points.
#
#   tools/fast-gate/fast-gate.sh [--diff <ref>] [--tier 0|1|2] [--probes a,b] [--smoke]
#   tools/fast-gate/fast-gate.sh --refresh-goldens [--probes a,b] [--force]
#
# THE CONTRACT: the full battery (tools/local-ci.sh — kernel-check ALL GREEN + run-gen argmax
# per affected model + run-spec K=1..8 + serve-smoke) gates the native change classes AGENTS.md
# names. A tag takes tools/release-battery.sh, which covers two qwen35-class checkpoints only.
# CPU-only tooling admission is defined in docs/TESTING.md; it grants no model qualification.
# fast-gate accelerates the loop between battery points by running only the gates a diff
# actually needs (docs/TESTING.md):
#
#   tier 0  seconds      workspace compile + kernel-check scoped to the touched sections
#                        (MEMRA_KC_FAST=1 / MEMRA_KC_ONLY=csv seams in kernel_check.rs)
#   tier 1  ~1-2 min     tier 0 + golden-token argmax probes: NGEN-token greedy generation on
#                        ONE model per affected kernel class, token-ids byte-compared against
#                        a PINNED golden (goldens/<id>.tokens). No llama runs, no N=5, no
#                        perf protocol. Spec-touching diffs add ONE single-K run-spec probe.
#   tier 2  full battery exec tools/local-ci.sh (unchanged).
#
# --smoke adds a perf smoke verdict per tier-1 probe from the SAME single run-gen rep:
# WARN >10% / FAIL >25% below the golden-point reference (goldens/<id>.perf). Catastrophic-
# regression tripwire ONLY (kernel fell off a fast path) — NOT publishable numbers; the
# published protocol stays N>=5 interleaved per research/benchmarks.md.
#
# Golden refresh protocol: goldens are (re)generated ONLY at full-battery green points —
# --refresh-goldens refuses a dirty tree without --force and records the git SHA per golden.
#
# GPU work runs under flock ~/.local/state/memra-5090.lock (shared-rig serialization) and each probe's raw
# output is tee'd to a log before parsing (evidence discipline: never parse a pipe).
set -uo pipefail
# CPU components use an isolated input view and never acquire a GPU.
if [ "${1:-}" = "--component" ]; then
    shift
    exec python3 "$(dirname "$0")/component.py" "$@"
fi
FG_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$FG_DIR/../.." && pwd)"
cd "$ROOT"

MODELS_TSV="$FG_DIR/models.tsv"
GOLDENS="$FG_DIR/goldens"
# MEMRA_GPU_LOCK, not MEMRA_GATE_LOCK: the v0.96.0 train standardised every gate on the one
# seam (round 2's convention). The DEFAULT path stays ~/.local/state/memra-5090.lock per the lock-path
# table in AGENTS.md — the path is what gives mutual exclusion, the var is only the override.
LOCK="${MEMRA_GPU_LOCK:-$HOME/.local/state/memra-5090.lock}"
LOCK_WAIT="${MEMRA_GPU_LOCK_WAIT:-7200}"
LOGDIR="${MEMRA_GATE_LOGDIR:-/tmp/fast-gate-$(date +%Y%m%d-%H%M%S)}"

DIFF_REF="HEAD"
TIER=1
PROBES_OVERRIDE=""
SMOKE=0
REFRESH=0
FORCE=0
PLAN_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --plan)   PLAN_ONLY=1; shift ;;
        --diff)   DIFF_REF="${2:?--diff needs a ref}"; shift 2 ;;
        --tier)   TIER="$2"; shift 2 ;;
        --probes) PROBES_OVERRIDE="$2"; shift 2 ;;
        --smoke)  SMOKE=1; shift ;;
        --refresh-goldens) REFRESH=1; shift ;;
        --force)  FORCE=1; shift ;;
        *) echo "fast-gate: unknown arg $1"; exit 2 ;;
    esac
done

case "$TIER" in 0|1|2) ;; *) echo "fast-gate: invalid tier $TIER"; exit 2 ;; esac
if [ "$PLAN_ONLY" = 1 ]; then
    exec python3 "$FG_DIR/plan.py" --diff "$DIFF_REF" --probes "$PROBES_OVERRIDE" --json
fi
mkdir -p "$LOGDIR"
T_START=$(date +%s)
stamp() { echo $(( $(date +%s) - T_START )); }
# A caller that already holds the lock on FD 9 (`gpulock run` passes it that way) runs the
# steps under it: a second flock on a fresh descriptor would wait on that very lock until
# the caller's lease expired. flock -n on the inherited FD succeeds only when that open
# file description owns the lock or the lock is free (it then takes it for this run). The
# probe runs at the first locked step, so a run that refuses before any GPU work takes no lock.
LOCK_INHERITED=
lockrun() {
    if [ -z "$LOCK_INHERITED" ]; then
        LOCK_INHERITED=0
        if [ "$(stat -L -c %d:%i /proc/self/fd/9 2>/dev/null)" = "$(stat -L -c %d:%i "$LOCK" 2>/dev/null)" ] \
            && flock -n 9 2>/dev/null; then
            LOCK_INHERITED=1
        fi
    fi
    if [ "$LOCK_INHERITED" = 1 ]; then "$@"; else flock -w "$LOCK_WAIT" "$LOCK" "$@"; fi
}

# ---------- tier 2 = the unchanged full battery ----------
if [ "$TIER" = "2" ]; then
    echo "fast-gate: tier 2 = the full battery (tools/local-ci.sh), unchanged."
    exec tools/local-ci.sh
fi

# ---------- probe registry ----------
probe_field() {  # id, field-no -> value
    awk -F'\t' -v id="$1" -v f="$2" '$0 !~ /^#/ && $1 == id { print $f; exit }' "$MODELS_TSV"
}
all_probe_ids() { awk -F'\t' '$0 !~ /^#/ && NF >= 5 { print $1 }' "$MODELS_TSV"; }

# ---------- audited diff -> plan ----------
python3 "$FG_DIR/plan.py" --diff "$DIFF_REF" --probes "$PROBES_OVERRIDE" \
    --out "$LOGDIR/plan.json" || exit 2
KC_SCOPE=none KC_CSV="" PLAN_PROBES="" PLAN_SPEC="" PLAN_DECISION="" PLAN_CONTRACTS=""
while IFS=$'\t' read -r key value; do
    case "$key" in
        scope) KC_SCOPE="$value" ;;
        sections) KC_CSV="$value" ;;
        probes) PLAN_PROBES="$value" ;;
        spec) PLAN_SPEC="$value" ;;
        decision) PLAN_DECISION="$value" ;;
        contracts) PLAN_CONTRACTS="$value" ;;
    esac
done < <(python3 "$FG_DIR/plan.py" --fields "$LOGDIR/plan.json")
[ -n "$PLAN_DECISION" ] || { echo "fast-gate: REFUSED missing plan"; exit 2; }
if [ "$PLAN_DECISION" = no-change ] && [ "$REFRESH" = 0 ]; then
    echo "fast-gate: no changes; NO VALIDATION performed. Use --probes to check a clean tree."
    exit 0
fi
if [ "$PLAN_DECISION" = cpu-only ] && [ "$REFRESH" = 0 ]; then
    # No Cargo/CUDA/model loading for a proven non-compiled input contract. A collector's
    # requested live-evidence campaign is a separate obligation, not proof supplied here.
    if [ -n "$PLAN_CONTRACTS" ]; then
        python3 tools/validation_plan.py contracts --selected "$PLAN_CONTRACTS" > "$LOGDIR/cpu-contracts.log" 2>&1 || {
            cat "$LOGDIR/cpu-contracts.log"; exit 1;
        }
        cat "$LOGDIR/cpu-contracts.log"
    else
        tools/docs-registry-census.sh > "$LOGDIR/docs.log" 2>&1 || { cat "$LOGDIR/docs.log"; exit 1; }
        python3 tools/check-support-states.py >> "$LOGDIR/docs.log" 2>&1 || { cat "$LOGDIR/docs.log"; exit 1; }
    fi
    git diff --check || exit 1
    echo "fast-gate: CPU/content contracts PASS; no native execution or model qualification."
    echo "  Native evidence obligations, if any, remain in $LOGDIR/plan.json."
    exit 0
fi
# This map is a development diagnostic, not an admitted model dependency closure.
# Make unknown scope explicit before spending build/model-loading time.
if [ "$PLAN_DECISION" = expand ] && [ -z "$PROBES_OVERRIDE" ] && [ "$REFRESH" = 0 ]; then
    echo "fast-gate: incomplete coverage. Review plan.json; use tier 2 at the qualification checkpoint."
    echo "  Explicit --probes may run named diagnostics, but cannot qualify the expanded plan."
    exit 2
fi
echo "  logs: $LOGDIR"

# Refuse unavailable data before paying for a release build or acquiring a lock.
if [ "$TIER" = 1 ] && [ "$REFRESH" = 0 ]; then
    for id in ${PLAN_PROBES//,/ } ${PLAN_SPEC//,/ }; do
        kind=$(probe_field "$id" 2)
        [ "$kind" = cmd ] && continue
        model=$(probe_field "$id" 3); prompt=$(probe_field "$id" 4)
        [ -s "$model" ] || { echo "  $id: SKIP (no model at $model); REFUSED before build"; exit 2; }
        prompt=${prompt#@}
        [ -s "$ROOT/$prompt" ] || { echo "  $id: REFUSED missing/empty prompt $prompt before build"; exit 2; }
        if [ "$kind" != gspec ] && [ ! -s "$GOLDENS/$id.tokens" ]; then
            echo "  $id: NO GOLDEN pinned; REFUSED before build"
            exit 2
        fi
    done
fi

# ---------- shared probe runner ----------
# run_probe <id> <mode:check|refresh> -> sets PROBE_VERDICT (PASS/FAIL/SKIP) and PROBE_TOKS
run_probe() {
    local id="$1" mode="$2"
    PROBE_VERDICT="FAIL"; PROBE_TOKS=""
    local kind model prompt ngen extra
    kind=$(probe_field "$id" 2); model=$(probe_field "$id" 3)
    prompt=$(probe_field "$id" 4); ngen=$(probe_field "$id" 5); extra=$(probe_field "$id" 6)
    [ -z "$kind" ] && { echo "  $id: UNKNOWN probe id"; return 1; }
    # kind=cmd: a self-gating check command (host unit tests / GPU oracle gates like
    # sample-check). Gate = exit 0. No golden (the command IS its own reference); refresh
    # skips these. col3 = command, col4 = args (or -), col6 = extra env.
    if [ "$kind" = "cmd" ]; then
        local log="$LOGDIR/probe-$id.log"
        local envs=()
        [ "$extra" != "-" ] && [ -n "$extra" ] && { local kv; for kv in $extra; do envs+=("$kv"); done; }
        # shellcheck disable=SC2206
        local cmdline=($model); [ "$prompt" != "-" ] && cmdline+=($prompt)
        # A command under target/ (models.tsv's samp row) is a cargo product: run what the build wrote.
        [ "${cmdline[0]#target/}" != "${cmdline[0]}" ] && cmdline[0]="${CARGO_TARGET_DIR:-target}/${cmdline[0]#target/}"
        # An absolute-path argument is an artifact (a model, a drafter). One this rig lacks SKIPs
        # by name before the command runs, like a model probe's missing model; a SKIP still
        # fails the run (dsparkq38, memra#1159).
        local arg
        for arg in "${cmdline[@]:1}"; do
            case "$arg" in
                /*) [ -e "$arg" ] || { echo "  $id: SKIP (no artifact at $arg)"; PROBE_VERDICT="SKIP"; return 1; } ;;
            esac
        done
        local t0 t1; t0=$(date +%s)
        lockrun env "${envs[@]}" timeout 900 "${cmdline[@]}" > "$log" 2>&1
        local rc=$?; t1=$(date +%s)
        if [ $rc -ne 0 ]; then
            echo "  $id: FAIL (exit $rc, $((t1-t0))s) — tail:"; tail -4 "$log" | sed 's/^/      /'
            return 1
        fi
        [ -s "$log" ] || { echo "  $id: FAIL (empty command evidence)"; return 1; }
        # A self-gating script that SKIPs (missing model/artifact) also exits 0, which is
        # indistinguishable from a real pass by exit code alone — that hole reported
        # chunkinv/chunkinvc as "PASS (0s)" on a rig lacking the 9B artifact (found on the
        # 188-SM pod during the v0.70.0 release battery). Read the script's own verdict word.
        if grep -qE "^[a-zA-Z0-9_-]+: *SKIP" "$log"; then
            echo "  $id: SKIP ($(grep -m1 -oE 'SKIP.*' "$log" | cut -c1-90))"
            PROBE_VERDICT="SKIP"; PROBE_LAST_LOG="$log"
            return 1
        fi
        echo "  $id: PASS (self-gating check green, $((t1-t0))s)"
        PROBE_VERDICT="PASS"; PROBE_LAST_LOG="$log"
        return 0
    fi
    [ -f "$model" ] || { echo "  $id: SKIP (no model at $model)"; PROBE_VERDICT="SKIP"; return 1; }
    local log="$LOGDIR/probe-$id.log"
    local envs=("MEMRA_NGEN=$ngen" "MEMRA_NMEASURE=0")
    [ "$extra" != "-" ] && [ -n "$extra" ] && { local kv; for kv in $extra; do envs+=("$kv"); done; }
    local bin args=()
    case "$kind" in
        spec)  bin="${CARGO_TARGET_DIR:-target}"/release/run-spec ;;
        gspec) bin="${CARGO_TARGET_DIR:-target}"/release/gemma-gate ;;
        *)     bin="${CARGO_TARGET_DIR:-target}"/release/run-gen ;;
    esac
    if [ "${prompt:0:1}" = "@" ]; then
        envs+=("MEMRA_PROMPT_FILE=$ROOT/${prompt:1}")
    else
        # raw token-ids file (family-pinned ids)
        # shellcheck disable=SC2207
        args=($(cat "$ROOT/$prompt"))
    fi
    local t0 t1; t0=$(date +%s)
    lockrun env "${envs[@]}" timeout 900 "$bin" "$model" "${args[@]}" > "$log" 2>&1
    local rc=$?; t1=$(date +%s)
    if [ $rc -ne 0 ]; then
        echo "  $id: FAIL (exit $rc, $((t1-t0))s) — tail:"; tail -4 "$log" | sed 's/^/      /'
        return 1
    fi
    # gates from the raw log (parse the log, never the pipe)
    if [ "$kind" = "gspec" ]; then
        # gemma-gate spec self-compares vs plain IN the run — "stream agreement n/n" full = PASS.
        local agree
        agree=$(grep -oE "stream agreement [0-9]+/[0-9]+" "$log" | tail -1)
        local a="${agree#stream agreement }"
        if [ -z "$agree" ] || [ "${a%/*}" != "${a#*/}" ] || [ "${a%/*}" = 0 ]; then
            echo "  $id: FAIL (stream agreement '${agree:-absent}', $((t1-t0))s)"; return 1
        fi
        echo "  $id: PASS ($agree, $((t1-t0))s)"
        PROBE_VERDICT="PASS"; PROBE_LAST_LOG="$log"
        return 0
    elif [ "$kind" = "spec" ]; then
        grep -q "SELF-CONSISTENCY PASS" "$log" || { echo "  $id: FAIL (no SELF-CONSISTENCY PASS, $((t1-t0))s)"; return 1; }
    else
        # " MATCH$" cannot match "MISMATCH" (the char before its MATCH substring is 'S').
        grep -qE "argmax=[0-9]+ +decode argmax=[0-9]+ .* MATCH$" "$log" || { echo "  $id: FAIL (no argmax MATCH, $((t1-t0))s)"; return 1; }
        grep -q "MISMATCH-STRUCTURED" "$log" && { echo "  $id: FAIL (batched-prime MISMATCH-STRUCTURED, $((t1-t0))s)"; return 1; }
    fi
    # ^-anchored: "prompt tokens: [...]" also contains the substring — pin the GENERATED line
    # (run-gen "tokens: [...]" at col 0; run-spec indents its plain-generate line "  tokens:").
    PROBE_TOKS=$(grep -oE "^ *tokens: \[[0-9, ]*\]" "$log" | head -1 | sed 's/^ *//')
    [ -n "$PROBE_TOKS" ] || { echo "  $id: FAIL (no generated-tokens line, $((t1-t0))s)"; return 1; }
    echo "$PROBE_TOKS" | grep -qE '[0-9]+' || {
        echo "  $id: FAIL (zero generated token IDs, $((t1-t0))s)"; return 1;
    }
    if [ "$mode" = "check" ]; then
        local gfile="$GOLDENS/$id.tokens"
        if [ ! -f "$gfile" ]; then
            echo "  $id: gates green but NO GOLDEN pinned ($((t1-t0))s) — run --refresh-goldens at a battery-green point"
            PROBE_VERDICT="SKIP"; return 1
        fi
        local golden; golden=$(sed -n '2p' "$gfile")
        if [ "$PROBE_TOKS" != "$golden" ]; then
            echo "  $id: FAIL — TOKEN DIVERGENCE vs golden ($(sed -n '1p' "$gfile"), $((t1-t0))s)"
            echo "      golden: ${golden:0:100}..."
            echo "      got:    ${PROBE_TOKS:0:100}..."
            return 1
        fi
        echo "  $id: PASS (gates green + golden token-identical, $((t1-t0))s)"
        # perf smoke (--smoke): single-rep tripwire, wide band, never a published number.
        if [ "$SMOKE" = 1 ] && [ -f "$GOLDENS/$id.perf" ]; then
            local toks ref
            toks=$(grep -oE "= [0-9.]+ tok/s" "$log" | tail -1 | grep -oE "[0-9.]+")
            ref=$(sed -n '2p' "$GOLDENS/$id.perf")
            if [ -n "$toks" ] && [ -n "$ref" ]; then
                local drop delta
                drop=$(awk -v n="$toks" -v r="$ref" 'BEGIN{printf "%.1f",(r-n)/r*100}')
                delta=$(awk -v n="$toks" -v r="$ref" 'BEGIN{printf "%+.1f",(n-r)/r*100}')
                if awk -v d="$drop" 'BEGIN{exit !(d>25)}'; then
                    echo "  $id: PERF-SMOKE FAIL — $toks tok/s vs golden-point $ref ($delta%, catastrophic; single rep, diagnose w/ full protocol)"
                    return 1
                elif awk -v d="$drop" 'BEGIN{exit !(d>10)}'; then
                    echo "  $id: PERF-SMOKE WARN — $toks tok/s vs golden-point $ref ($delta%; single rep, NOT evidence — re-measure per research/benchmarks.md)"
                else
                    echo "  $id: perf-smoke ok ($toks tok/s vs $ref, $delta%; single rep, informational)"
                fi
            fi
        fi
    fi
    PROBE_VERDICT="PASS"
    PROBE_LAST_LOG="$log"
    return 0
}

# ---------- golden refresh (battery-green points ONLY) ----------
if [ "$REFRESH" = 1 ]; then
    git rev-parse --verify HEAD >/dev/null 2>&1 || {
        echo "fast-gate: REFUSED golden refresh without Git provenance"; exit 2;
    }
    if ! git diff --quiet || ! git diff --cached --quiet; then
        if [ "$FORCE" != 1 ]; then
            echo "fast-gate: refusing --refresh-goldens on a dirty tree (goldens pin battery-green"
            echo "commits, never mid-dev states). Commit/stash first, or --force if you know better."
            exit 2
        fi
        echo "fast-gate: WARNING — refreshing goldens on a DIRTY tree (--force)."
    fi
    mkdir -p "$GOLDENS" "$LOGDIR"
    # The goldens are stamped with HEAD, so they must come from HEAD's binaries: build first,
    # exactly as tier 0 does (a refresh used to run whatever an older build had left).
    cargo build --release > "$LOGDIR/build.log" 2>&1 || {
        echo "fast-gate: REFUSED golden refresh: BUILD FAIL"; tail -12 "$LOGDIR/build.log"; exit 1;
    }
    SHA=$(git rev-parse --short HEAD); TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    ids="${PROBES_OVERRIDE:-$(all_probe_ids | tr '\n' ',' | sed 's/,$//')}"
    echo "== fast-gate: refreshing goldens at $SHA ($TS) =="
    FAILS=0 SKIPS=0 REFRESHED=0
    for id in ${ids//,/ }; do
        # gspec (in-run stream agreement) and cmd (self-gating check) probes pin no golden.
        case "$(probe_field "$id" 2)" in gspec|cmd) continue ;; esac
        if ! run_probe "$id" refresh; then
            if [ "$PROBE_VERDICT" = SKIP ] && [ -z "$PROBES_OVERRIDE" ]; then
                SKIPS=$((SKIPS+1))
            else
                FAILS=$((FAILS+1))
            fi
            continue
        fi
        { echo "# golden @ $SHA $TS ngen=$(probe_field "$id" 5) model=$(probe_field "$id" 3)";
          echo "$PROBE_TOKS"; } > "$GOLDENS/$id.tokens"
        toks=$(grep -oE "= [0-9.]+ tok/s" "$PROBE_LAST_LOG" | tail -1 | grep -oE "[0-9.]+")
        [ -n "${toks:-}" ] && { echo "# single-rep tok/s @ $SHA $TS (smoke reference only, NOT evidence)";
                                echo "$toks"; } > "$GOLDENS/$id.perf"
        echo "  $id: golden pinned ($(echo "$PROBE_TOKS" | grep -oE '[0-9]+' | wc -l) ids)"
        REFRESHED=$((REFRESHED+1))
    done
    echo "goldens refresh: $REFRESHED written, $SKIPS unavailable, $FAILS fail; no validation claimed."
    [ "$FAILS" -eq 0 ] && [ "$REFRESHED" -gt 0 ] || exit 1
    exit 0
fi

# ---------- tier 0: compile + scoped kernel-check ----------
echo "== fast-gate tier 0 =="
T0A=$(date +%s)
cargo build --release > "$LOGDIR/build.log" 2>&1 || { echo "  BUILD FAIL:"; tail -12 "$LOGDIR/build.log"; exit 1; }
T0B=$(date +%s)
echo "  build: OK ($((T0B-T0A))s)"
case "$KC_SCOPE" in
    none)
        echo "  kernel-check: SKIP (no matched kernel scope)" ;;
    all)
        lockrun "${CARGO_TARGET_DIR:-target}"/release/kernel-check > "$LOGDIR/kernel-check.log" 2>&1 \
            || { echo "  kernel-check FAIL:"; tail -6 "$LOGDIR/kernel-check.log"; exit 1; }
        echo "  kernel-check (FULL): GREEN ($(( $(date +%s) - T0B ))s)" ;;
    synthetic)
        lockrun env MEMRA_KC_FAST=1 "${CARGO_TARGET_DIR:-target}"/release/kernel-check > "$LOGDIR/kernel-check.log" 2>&1 \
            || { echo "  kernel-check FAIL:"; tail -6 "$LOGDIR/kernel-check.log"; exit 1; }
        echo "  kernel-check (synthetic arms): GREEN ($(( $(date +%s) - T0B ))s)" ;;
    csv)
        lockrun env "MEMRA_KC_ONLY=$KC_CSV" "${CARGO_TARGET_DIR:-target}"/release/kernel-check > "$LOGDIR/kernel-check.log" 2>&1 \
            || { echo "  kernel-check FAIL:"; tail -6 "$LOGDIR/kernel-check.log"; exit 1; }
        echo "  kernel-check (synthetic + $KC_CSV): GREEN ($(( $(date +%s) - T0B ))s)" ;;
esac
echo "tier 0: requested diagnostics passed ($(stamp)s total)"
[ "$TIER" = "0" ] && exit 0

# ---------- tier 1: golden-token probes ----------
echo "== fast-gate tier 1 =="
FAILS=0
for id in ${PLAN_PROBES//,/ } ${PLAN_SPEC//,/ }; do
    run_probe "$id" check || FAILS=$((FAILS+1))
done
[ -z "$PLAN_PROBES$PLAN_SPEC" ] && echo "  no probes in plan (diff touches no probed dispatch class)"
echo "tier 1: requested diagnostics, $FAILS fail ($(stamp)s total)"
echo
echo "fast-gate is the DEV-LOOP gate only — the full battery (tools/local-ci.sh + perf stage)"
echo "gates the full-battery change classes in AGENTS.md; a tag takes tools/release-battery.sh"
echo "(two qwen35-class checkpoints only)."
echo "CPU-only tooling uses the admission rules in docs/TESTING.md."
[ "$FAILS" -eq 0 ] || exit 1
