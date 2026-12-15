#!/usr/bin/env bash
# Caller holds the GPU lease. Run from the input kit, using two native builds.
set -euo pipefail
target=${1:?EXL3 checkpoint}
draft=${2:?Tether v4 export}
baseline=${3:?baseline binary directory}
wide=${4:?wide binary directory}
out=${5:?fresh receipt directory}
py=${PYTHON:-.venv/bin/python}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
mkdir "$out"
echo '4bca9c6a544c0fa09b29d8919ae16936543ff9bed001ec39f96826b8fed43a3e  bank-bytes-goldens.tsv' |sha256sum -c -
cp bank-bytes-goldens.tsv "$out/"
sha256sum "$baseline/qwen4exp_ids" "$wide"/{qwen4exp_ids,qwen4exp_gpu_gate,tether_parity} \
    "$target/MANIFEST.sha256" "$draft"/{config.json,model.safetensors} "$0" \
    scripts/ada_{ab,bench,campaign,compare,native}.py edges-v2/test.jsonl \
    warmed/{cases.json,speed.jsonl} tether-ref.sha256 >"$out/program.sha256"
(cd tether-ref && sha256sum --quiet -c ../tether-ref.sha256)
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
"$wide/qwen4exp_gpu_gate" "$out/gate.tsv" >"$out/gate.log" 2>&1
"$wide/tether_parity" "$draft" tether-ref >"$out/parity.log" 2>&1
grep -q '^width=8 layers=5 .* PASS$' "$out/parity.log"
run() {
    "$py" scripts/ada_campaign.py memra "$target" "$out/$1" --bin "$wide/qwen4exp_ids" \
        --chunk 128 --inputs "$2" --suite "$3" "${@:4}" |tee "$out/$1.log"
}
run boundary edges-v2 test --tether "$draft" --depths 0 3 4 5 6 7 8
run speed warmed speed --tether "$draft" --depths 0 2 3 4 5 7 8
run mtp warmed speed --depths 2
"$py" scripts/ada_compare.py "$out"/{speed,mtp}/*.decoded.jsonl |tee "$out/matched.tsv"
"$py" scripts/ada_ab.py "$target" "$out/ab" "$wide/qwen4exp_ids" \
    --other "$baseline/qwen4exp_ids" --chunk 128 --inputs warmed --depth 4 --tether "$draft" |tee "$out/ab.log"
PYTHONPATH=scripts "$py" - "$out" <<'PY' |tee "$out/check.log"
from pathlib import Path
import sys
from ada_campaign import compare, load
out = Path(sys.argv[1])
ref = out / "speed/speed-k0.jsonl"
compare(ref, out / "mtp/speed-k2.jsonl")
for path in sorted((out / "ab").glob("p?-?.jsonl")):
    compare(ref, path)
for path in sorted((out / "speed").glob("speed-k[1-8].jsonl")):
    cfg, *rows = load(path)
    stats = [r["spec"] for r in rows if r["kind"] == "speed"]
    if cfg["drafter"] != "tether-v4" or len(stats) != 16:
        raise ValueError(f"unexpected arm: {path}")
    if any(not 0 <= s["accepted"] <= s["drafted"] or not 0 < s["rounds"] <= s["drafted"]
           or s["draft_prefill_ms"] != 0 for s in stats):
        raise ValueError(f"unexpected counters: {path}")
    print(path, {key: sum(s[key] for s in stats)
                 for key in ("accepted", "drafted", "rounds", "verify_ms", "draft_ms")})
PY
