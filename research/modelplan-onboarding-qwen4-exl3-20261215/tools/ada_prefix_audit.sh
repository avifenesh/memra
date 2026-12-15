#!/usr/bin/env bash
# Run under a GPU lease with the eight-slot reference, real-gate inputs
# and short Tether regression fixture. Timings are not scored.
set -euo pipefail
target=${1:?EXL3 target}
draft=${2:?Tether v4 weights}
bin=${3:?probe binary directory}
controls=${4:?baseline results with test-k0.jsonl and test-k8.jsonl}
out=${5:?new output directory}
mkdir "$out"
unset NVIDIA_TF32_OVERRIDE
unset MEMRA_Q4E_EXL3_TRUNK MEMRA_Q4E_SEAMS
sha256sum "$bin"/{qwen4exp_gpu_gate,qwen4exp_real_gate,tether_parity,qwen4exp_ids} \
    "$target/MANIFEST.sha256" "$draft"/{model.safetensors,config.json} \
    "$controls"/test-k{0,8}.jsonl short/test.jsonl "$0" scripts/ada_rewind.sh \
    tether-ref/oracle.json bank-bytes-goldens.tsv >"$out/program.sha256"
sha256sum -c - <<'HASHES'
4bca9c6a544c0fa09b29d8919ae16936543ff9bed001ec39f96826b8fed43a3e  bank-bytes-goldens.tsv
ed15222479da8295a70114f2a9462db6f53cd2709af12af27a24fc9a1088be2e  tether-ref/oracle.json
20c7a1f9152ac2df26fa9281d425931a98a84659aab50c64b67c5caaad06fc68  short/test.jsonl
HASHES
(cd tether-ref && sha256sum --quiet -c ../tether-ref.sha256)
cp bank-bytes-goldens.tsv "$out/"
# Run the synthetic F32 oracle without the checkpoint's Q8 cache settings.
NVIDIA_TF32_OVERRIDE=0 "$bin/qwen4exp_gpu_gate" "$out/gate.tsv" >"$out/gate.log" 2>&1
export MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0
"$bin/tether_parity" "$draft" tether-ref >"$out/parity.log" 2>&1
grep '^width=8 layers=5 .* PASS$' "$out/parity.log"
"$bin/tether_parity" --rollback "$target" >"$out/measure.jsonl" 2>"$out/measure.log"
bash scripts/ada_rewind.sh "$target" "$bin/qwen4exp_real_gate" ada-goldens "$out/replay"
for mt in 1 0; do
    MEMRA_Q4E_SEAMS="$MEMRA_Q4E_SEAMS,gdnmt=$mt" \
        "$bin/qwen4exp_ids" "$target" 8 128 --tether "$draft" \
        <short/test.jsonl >"$out/k8-mt$mt.jsonl" 2>"$out/k8-mt$mt.log"
done
python3 - "$out" "$controls" <<'PY'
from pathlib import Path
import sys,json
out, controls = map(Path, sys.argv[1:])
def load(p):
    return list(map(json.loads,p.read_text().splitlines()))
measure = load(out/"measure.jsonl")
assert [x["width"] for x in measure] == list(range(2,10))
for row in measure:
    assert row["capacity"] == 1100 and row["ring"] == 256
    assert row["rollback_bytes"] == row["after"]-row["before"]
    assert 11632640 + row["width"]*63930372 - row["rollback_bytes"] == 62914560
print("All widths saved 62,914,560 bytes per sequence")
_, *plain = load(controls/"test-k0.jsonl")
_, *baseline = load(controls/"test-k8.jsonl")
for mt in (1,0):
    cfg,*rows = load(out/f"k8-mt{mt}.jsonl")
    assert cfg["tf32_override"] is None and cfg["drafter"]=="tether-v4" and cfg["depth"]==8
    assert len(rows)==13 and cfg["seams"].endswith(f"gdnmt={mt}")
    for row,old,ref in zip(rows,baseline,plain,strict=True):
        assert all(row[k]==old[k]==ref[k] for k in ("name","prompt","tokens","processed","stop"))
        s = row["spec"]
        assert all(s[k]==old["spec"][k] for k in ("accepted","drafted","rounds"))
        assert sum(s["accept_hist"])==s["rounds"]
        assert sum(i*v for i,v in enumerate(s["accept_hist"]))==s["accepted"]
    print("gdnmt",mt,"13 matching tokens, stops and counters")
PY
