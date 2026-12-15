#!/usr/bin/env bash
# The caller holds the GPU lease. Both controls run under the same binary.
set -euo pipefail
ck=${1:?target}
bin=${2:?binary directory}
draft=${3:?Tether export}
out=${4:?new output directory}
py=${PYTHON:-.venv/bin/python}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
mkdir "$out"
sha256sum "$bin"/{qwen4exp_ids,tether_parity} "$ck/MANIFEST.sha256" "$draft"/{config.json,model.safetensors} \
  "$0" scripts/ada_{bench,native,campaign,compare}.py edges-v2/test.jsonl warmed/speed.jsonl \
  inputs/short-retrieval.jsonl tether-ref.sha256 >"$out/program.sha256"
grep -q '^608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e  ' "$out/program.sha256"
grep -Eq '^(4e8f6e748ae644b773321b11501eb954c24095cdac506a6bba83fc08dbaf4571|ad610adc0a86c6988079cc009ac8564fbcac23b08a0a49d5d7ae9ef0d0c3e6e1)  ' "$out/program.sha256"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
(cd tether-ref && sha256sum --quiet -c ../tether-ref.sha256)
"$bin/tether_parity" "$draft" tether-ref 2>&1 |tee "$out/parity.log"
run() {
    "$py" scripts/ada_campaign.py memra "$ck" "$out/$1" --bin "$bin/qwen4exp_ids" \
        --chunk 128 --inputs "$2" --suite "$3" "${@:4}" |tee "$out/$1.log"
}
run boundary edges-v2 test --tether "$draft" --depths 0 1 3 8
run speed warmed speed --tether "$draft" --depths 0 2 3 4 5 7 8
run mtp warmed speed --depths 2
run long inputs short-retrieval --tether "$draft" --depths 0 3
"$py" scripts/ada_compare.py "$out"/{speed,mtp}/*.decoded.jsonl |tee "$out/matched.tsv"
PYTHONPATH=scripts "$py" - "$out" <<'PY' |tee "$out/acceptance.tsv"
from pathlib import Path
import sys
from ada_campaign import load, compare
out=Path(sys.argv[1])
compare(out/"speed/speed-k0.jsonl",out/"mtp/speed-k2.jsonl")
print("arm\taccepted\tdrafted\trounds\tverify_ms\tdraft_ms\tone_plus_accepted_per_round\temitted_per_round")
for path in sorted(out.glob("*/speed-k[1-8].jsonl")):
    cfg,*rows=load(path)
    expected="mtp" if path.parent.name=="mtp" else "tether-v4"
    if cfg["drafter"]!=expected or cfg["depth"]!=int(path.stem[-1]):
        raise ValueError(f"wrong drafter: {path}")
    stats=[r["spec"] for r in rows if r["kind"]=="speed"]
    if len(stats)!=16 or any(not 0<=s["accepted"]<=s["drafted"] or not 0<s["rounds"]<=s["drafted"]
                            or (expected=="tether-v4" and s["draft_prefill_ms"]!=0) for s in stats):
        raise ValueError(f"bad acceptance counters: {path}")
    totals=[sum(s[k] for s in stats) for k in ("accepted","drafted","rounds","verify_ms","draft_ms")]
    emitted = sum(s["round_wall_ms"][-1][0] - 1 -
                  s.get("plain_steps", len(s["round_wall_ms"]) - s["rounds"]) for s in stats)
    print(path,*totals,1+totals[0]/totals[2],emitted/totals[2],sep="\t")
PY
