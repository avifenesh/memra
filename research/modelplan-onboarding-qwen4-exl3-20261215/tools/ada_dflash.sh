#!/usr/bin/env bash
# Run after the independent causal drafter parity gate, under the GPU lease.
set -euo pipefail
ck=${1:?checkpoint}
kit=${2:?directory with qwen4exp_ids and dflash2_parity}
draft=${3:?DFlash2 export}
out=${4:?fresh evidence directory}
py=${PYTHON:-.venv/bin/python}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
export MEMRA_DFLASH_PREC=${MEMRA_DFLASH_PREC:-q4}
mkdir "$out"
sha256sum "$kit"/{qwen4exp_ids,dflash2_parity} "$ck/MANIFEST.sha256" "$draft"/{config.json,model.safetensors} \
  "$0" scripts/ada_{bench,native,campaign,compare}.py edges-v2/{cases.json,test.jsonl} warmed/{cases.json,speed.jsonl} >"$out/program.sha256"
grep -q '^62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  ' "$out/program.sha256"
grep -q '^50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  ' "$out/program.sha256"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
run() {
    "$py" scripts/ada_campaign.py memra "$ck" "$out/$1" --bin "$kit/qwen4exp_ids" \
        --chunk 128 --inputs "$2" --suite "$3" "${@:4}" |tee "$out/$1.log"
}
run boundary edges-v2 test --dflash2 "$draft" --depths 0 2 4 7
run speed warmed speed --dflash2 "$draft" --depths 0 2 3 4
run mtp warmed speed --depths 2
PYTHONPATH=scripts "$py" -c 'from pathlib import Path; import ada_campaign,sys; ada_campaign.compare(*map(Path,sys.argv[1:]))' \
    "$out/speed/speed-k0.jsonl" "$out/mtp/speed-k2.jsonl"
"$py" scripts/ada_compare.py "$out"/{speed,mtp}/*.decoded.jsonl |tee "$out/matched.tsv"
"$py" - "$out" <<'PY' |tee "$out/acceptance.tsv"
import json, pathlib, sys
print("arm\taccepted\tdrafted\trounds\tverify_ms\tdraft_ms")
for path in sorted(pathlib.Path(sys.argv[1]).glob("*/speed-k[1-7].jsonl")):
    rows = list(map(json.loads, path.read_text().splitlines()))
    timed = [x["spec"] for x in rows if x["kind"]=="speed"]
    assert len(timed)==16 and all(s["drafted"]>0 for s in timed)
    print(str(path),*(sum(r[k] for r in timed) for k in ("accepted","drafted","rounds","verify_ms","draft_ms")),sep="\t")
PY
