#!/bin/bash
# measure.sh "DEADLINE": the lane's whole 5090 campaign, unattended and resumable. One gpulock hold per plan
# (at most 29 min, first come first served, so other lanes go in between). Nothing starts within 35 min of the
# deadline. A plan that fails twice is given up; two such plans in a row stop the campaign. State: logs/measure.txt, results/SUMMARY.txt
R=$HOME/.cache/memra-exact-spec; N=$R/new; L=$R/logs; end=$(date -d "$1" +%s) || exit 2
cd "$R" || exit 1; mkdir -p traces results; bad=0
exec 8> "$L/measure.lock"; flock -n 8 || { echo "already running"; exit 1; }
say() { echo "$(date +%d.%H:%M) $*" >> "$L/measure.txt"; }
report() { { echo "== $(date)"; uv run -q python3 "$N/summarize.py" $(ls results/plan*.jsonl | grep -v gpu); echo "== heat per run"; cat results/plan*.gpu.jsonl; echo "== surprisal minus entropy"; ls traces/*.jsonl > /dev/null 2>&1 && nice -n 10 python3 "$N/analyze.py" traces/*.jsonl; cat results/choose.txt 2>/dev/null; } > results/SUMMARY.txt 2>&1; }
hold() { # plan [--perf]
  local n=$1 rc try; [ -f "$N/plan$n.json" ] || return 0
  for try in 1 2 3; do
    local left=$((end - $(date +%s))); [ $left -gt 2100 ] || { say "plan $n not started: deadline"; return 9; }
    GPULOCK_WHO=memra gpulock run --ttl 29m --wait $((left - 1800))s ${2:-} --for "memra lane exact-cut plan $n" -- uv run -q python3 new/campaign.py "new/plan$n.json" "results/plan$n.jsonl" 21 >> "$L/plan$n.log" 2>&1 8>&-; rc=$?
    say "plan $n try $try exit $rc"; report
    case $rc in 0) bad=0; return 0;; 4) ;; *) [ $try -lt 2 ] || { bad=$((bad + 1)); say "plan $n given up"; [ $bad -lt 2 ] || { say "stopped: two plans in a row failed"; return 8; }; return 0; };; esac
  done
}
say "start, deadline $1"
waitfor --file "$L/bins.done" --timeout 8h --every 30s --quiet > /dev/null || { say "no binaries"; exit 1; }
for b in after before; do [ -x "bin/server-$b" ] || { say "server-$b missing"; exit 1; }; done
for p in 1a 5a 5b 5c 1b "2a --perf" "2b --perf" 8 "4a --perf" "4b --perf" "3a --perf" "3b --perf" choose 7-agentic 7-radixark 7-tether "6 --perf"; do
  case $p in
    choose) nice -n 10 timeout 10m uv run -q --with numpy python3 "$N/choose.py" > results/choose.txt 2>&1; say "choose exit $?";;
    7-*) hold "$p" --perf || break;;
    *) hold $p || break;;
  esac
  [ "$p" = 1a ] && echo "plan 1a finished" > "$L/gpu1.done"
done
report; say "end"; echo end > "$L/measure.done"
