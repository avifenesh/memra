#!/bin/bash
# Short Tether plan: only the 16 prompts below 4K tokens, so every request stays on the conversation slot,
# where the route drafts with Tether (plans 3a and 3b sent 22 of 24 prompts to the side slot, which does not).
set -eu
R=$HOME/.cache/memra-exact-spec; N=$R/new
grep -v '"kind": *"doc"' "$R/cases.jsonl" > "$R/cases-short.jsonl"; wc -l "$R/cases-short.jsonl"
sed "s#/cases.jsonl#/cases-short.jsonl#g" "$N/campaign.py" > "$N/campaign_short.py"
python3 - "$N" <<'E'
import json,sys
b=lambda s,r:dict(bin='server-'+s,drafter='tether',cutoff=0.2,arm=s+'-tether-0.2',runs=r)
g=dict(seed=1,greedy=True,text=True)
json.dump([b('before',[dict(seed=1),g]),b('after',[dict(seed=1),g])],open(sys.argv[1]+'/plan9a.json','w'))
json.dump([b('after',[dict(seed=2),dict(seed=3)]),b('before',[dict(seed=2),dict(seed=3)])],open(sys.argv[1]+'/plan9b.json','w'))
E
cd "$R"
for p in 9a 9b; do
  GPULOCK_WHO=memra gpulock run --ttl 29m --wait 40m --perf --for "memra lane exact-cut plan $p, short Tether rerun" -- uv run -q python3 new/campaign_short.py new/plan$p.json results/plan$p.jsonl 21 >> logs/plan$p.log 2>&1 && rc=0 || rc=$?
  echo "$(date +%d.%H:%M) plan $p exit $rc" >> logs/measure.txt
done
echo done > logs/plan9.done
