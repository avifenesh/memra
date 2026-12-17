#!/usr/bin/env bash
# Under a GPU lease, exercise every prefix, including full acceptance,
# with one persistent sequence per scan implementation.
set -euo pipefail
target=${1:?EXL3 target}
gate=${2:?qwen4exp_real_gate}
gold=${3:?probe directory with input-ids.txt and manifest.tsv}
out=${4:?new receipt directory}
mkdir "$out"
python3 - "$out/pattern.csv" <<'PY'
import sys
with open(sys.argv[1], "x") as f:
    for t in range(2, 10):
        for keep in range(1, t+1):
            print(t, keep, sep=",", file=f)
    # Make a further decision after the last full-accept step.
    print("2,2", file=f)
PY
sha256sum "$target/MANIFEST.sha256" "$gate" "$gold"/{input-ids.txt,manifest.tsv} \
    "$0" "$out/pattern.csv" >"$out/program.sha256"
unset NVIDIA_TF32_OVERRIDE
for mt in 1 0; do
    MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0,gdnmt=$mt \
        "$gate" "$target" "$out" --label "mt$mt" --diet-at-load --ngram-mapped \
        --exl3-trunk-bf16 --goldens "$gold" --rewind-bit-replay "$out/pattern.csv" \
        --spec-k 8 >"$out/mt$mt.log" 2>&1 || { tail -8 "$out/mt$mt.log"; exit 1; }
done
python3 - "$out" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
pattern = [tuple(map(int, line.split(","))) for line in (root/"pattern.csv").read_text().splitlines()]
expected = [(i, t, k) for i, (t,k) in enumerate(pattern) for _ in range(k)]
for mt in (1, 0):
    lines = (root/f"rewind-bit-replay-mt{mt}.tsv").read_text().splitlines()
    assert lines[-1].endswith("pass=true") and any(f"gdnmt={mt}" in line for line in lines)
    records = [line.split("\t") for line in lines if line[:1].isdigit()]
    assert len(records) == len(expected)
    for n, (record, prefix) in enumerate(zip(records, expected)):
        assert record == [*map(str,prefix), str(n), "true"], record
    print("gdnmt", mt, len(pattern), "rounds,", len(records), "bit-identical full-vocabulary rows")
PY
