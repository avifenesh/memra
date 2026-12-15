#!/usr/bin/env bash
# Run under an exclusive GPU lease. The baseline and new build must differ
# only by the selector change. Keep raw outputs even if an arm fails.
set -euo pipefail
target=${1:?EXL3 target}
draft=${2:?Tether export}
base=${3:?baseline binary directory}
next=${4:?new binary directory}
out=${5:?fresh receipt directory}
py=${PYTHON:-.venv/bin/python}
mkdir "$out"
sha256sum "$target/MANIFEST.sha256" "$draft"/{config.json,model.safetensors} \
    "$base/qwen4exp_ids" "$next"/{qwen4exp_ids,tether_parity} \
    "$0" scripts/ada_{ab,bench,campaign,compare,native}.py \
    warmed/{speed.jsonl,cases.json} edges-v2/test.jsonl tether-ref.sha256 >"$out/program.sha256"
(cd tether-ref && sha256sum --quiet -c ../tether-ref.sha256)
"$next/tether_parity" "$draft" tether-ref >"$out/parity.log" 2>&1
grep -q '^width=8 layers=5 .* PASS$' "$out/parity.log"
"$py" scripts/ada_campaign.py memra "$target" "$out/boundary" --bin "$next/qwen4exp_ids" \
    --chunk 128 --inputs edges-v2 --suite test --tether "$draft" --depths 0 2 3 8 >"$out/boundary.log" 2>&1
for k in 3 2; do
    "$py" scripts/ada_ab.py "$target" "$out/ab-k$k" "$next/qwen4exp_ids" \
        --other "$base/qwen4exp_ids" --chunk 128 --inputs warmed --depth "$k" \
        --tether "$draft" |tee "$out/ab-k$k.log"
done
PYTHONPATH=scripts "$py" - "$out" <<'PY' |tee "$out/check.log"
from pathlib import Path
from statistics import median
from ada_campaign import compare, load
import sys
out = Path(sys.argv[1])
ref = out / "ab-k3/p1-b.jsonl"
for k in (2, 3):
    root = out / f"ab-k{k}"
    for arm in ("a", "b"):
        draft, verify = [], []
        for i in (1, 2, 3):
            path = root / f"p{i}-{arm}.jsonl"
            compare(ref, path)
            stats = [r["spec"] for r in load(path)[1:] if r["kind"] == "speed"]
            rounds = sum(s["rounds"] for s in stats)
            if len(stats) != 16 or not rounds or any(s["draft_prefill_ms"] for s in stats):
                raise ValueError(f"unmatched Tether run: {path}")
            draft.append(sum(s["draft_ms"] for s in stats)/rounds)
            verify.append(sum(s["verify_ms"] for s in stats)/rounds)
        print(k, arm, "median draft/verify milliseconds per round", median(draft), median(verify))
PY
