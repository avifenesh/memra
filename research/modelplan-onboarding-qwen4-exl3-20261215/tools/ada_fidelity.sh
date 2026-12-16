#!/usr/bin/env bash
# Run under the GPU lease. Keep the raw-output hashes; retire each scratch dump
# only after scoring and validating the complete JSONL receipt.
set -euo pipefail
ck=${1:?checkpoint}
gate=${2:?qwen4exp_real_gate}
out=${3:?fresh output directory}
py=${PYTHON:-.venv/bin/python}
export MEMRA_Q4E_PREFILL_CHUNK=128
export MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
mkdir "$out"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
sha256sum "$gate" "$ck/MANIFEST.sha256" inputs/{choice.ids,panel.ids,panel.npz} panel-check.ids >"$out/program.sha256"
dump() {
    local label=$1 mode=$2 src=$3
    "$gate" "$ck" "$out/$label" --label "$label" --diet-at-load --ngram-mapped \
        --exl3-trunk-bf16 "$mode" "$src" "$out/$label.f32" > "$out/$label.log" 2>&1 || {
        tail -12 "$out/$label.log"
        nvidia-smi
        exit 1
    }
    tail -1 "$out/$label.log"
    sha256sum "$out/$label.f32" |tee -a "$out/dumps.sha256"
}
dump fresh --panel panel-check.ids
dump extend --panel-extend panel-check.ids
mode=--panel
if cmp "$out/fresh.f32" "$out/extend.f32"; then
    mode=--panel-extend
fi
echo "$mode" >"$out/selected.txt"
for suite in choice panel; do
    flag=--dump
    if [[ $suite = choice ]]; then flag=--choice-dump; fi
    dump "$suite" "$mode" "inputs/$suite.ids"
    "$py" scripts/ada_bench.py "$out/$suite.jsonl" "$flag" "$out/$suite.f32"
    "$py" - "$out/$suite.jsonl" "$suite" <<'PY'
import json, sys
path, kind = sys.argv[1:]
rows = list(map(json.loads, open(path)))
if rows[-1] != {"kind":"complete"} or rows[0]["kind"] != "config":
    raise RuntimeError("missing receipt boundary")
data = rows[1:-1]
if len(data) != {"choice":120, "panel":288}[kind] or any(x["kind"] != kind for x in data):
    raise RuntimeError("incomplete receipt")
if kind == "choice":
    print(path, "correct", sum(x["correct"] for x in data))
else:
    print(path, "KL", sum(x["kl_tail"] for x in data)/len(data), "top1", sum(x["top1"] for x in data))
PY
    rm "$out/$suite.f32"
done
