#!/usr/bin/env bash
# Run after ada_tether_wide.sh on the same GPU, using the same kit.
set -euo pipefail
target=${1:?EXL3 target}
draft=${2:?Tether export}
base=${3:?baseline build}
wide=${4:?wide build}
prior=${5:?prior campaign directory}
out=${6:?fresh receipt directory}
py=${PYTHON:-.venv/bin/python}
mkdir "$out"
sha256sum --quiet -c "$prior/program.sha256"
sha256sum "$target/MANIFEST.sha256" "$draft"/{model.safetensors,config.json} \
    "$base/qwen4exp_ids" "$wide/qwen4exp_ids" "$0" scripts/ada_{ab,bench,campaign,native}.py \
    warmed/{cases.json,speed.jsonl} >"$out/program.sha256"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
cmp "$prior/device.csv" "$out/device.csv"
for arm in t5 t8 t3 m2; do
    args=()
    if [[ $arm == t* ]]; then args=(--tether "$draft"); fi
    "$py" scripts/ada_ab.py "$target" "$out/$arm" "$wide/qwen4exp_ids" \
        --other "$base/qwen4exp_ids" --depth "${arm:1}" --chunk 128 --inputs warmed \
        "${args[@]}" >"$out/$arm.log" 2>&1 || { tail -6 "$out/$arm.log"; exit 1; }
done
PYTHONPATH=scripts "$py" - "$prior" "$out" <<'PY' |tee "$out/check.log"
from ada_campaign import load, compare
from pathlib import Path
import json, sys
prior, out = map(Path, sys.argv[1:])
for name, directory in [("t4", prior/"ab"), *((a, out/a) for a in ("t5","t8","t3","m2"))]:
    counts = None
    depth = int(name[1:])
    expected = "mtp" if name[0] == "m" else "tether-v4"
    for i in range(1,4):
        for arm in "ab":
            path = directory/f"p{i}-{arm}.jsonl"
            compare(prior/"speed/speed-k0.jsonl", path)
            cfg,*rows = load(path)
            assert len(rows) == 26 and cfg["depth"] == depth and cfg["drafter"] == expected
            observed = [(r["name"],r["processed"],*(r["spec"][k] for k in ("accepted","drafted","rounds"))) for r in rows]
            if counts is None:
                counts = observed
            if counts != observed:
                raise ValueError(f"acceptance changed at {path}")
    result = json.loads((directory/"summary.json").read_text())
    if len(result["matched"]) != 16:
        raise ValueError(f"missing common cases: {name}")
    print("paired", name, *(result[k]["median_paired_ratio"] for k in ("decode","wall","ttft_ms")))
PY
