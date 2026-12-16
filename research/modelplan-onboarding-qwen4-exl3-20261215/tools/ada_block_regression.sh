#!/usr/bin/env bash
# Run on one leased GPU. The baseline directories contain the original
# depth-tagged JSONL requests, not decoded text or aggregate summaries.
set -euo pipefail
bin=${1:?binary directory}
target=${2:?EXL3 checkpoint}
tether=${3:?Tether export}
causal=${4:?causal DFlash2 export}
cases=${5:?boundary fixture}
tref=${6:?Tether baseline directory}
dref=${7:?DFlash2 baseline directory}
out=${8:?new output directory}
mkdir "$out"
unset NVIDIA_TF32_OVERRIDE
export MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0 MEMRA_DFLASH_PREC=q4
sha256sum "$bin/qwen4exp_ids" "$target/MANIFEST.sha256" "$cases" \
    "$tether"/{model.safetensors,config.json} "$causal"/{model.safetensors,config.json} \
    "$tref"/test-k{0,1,3,8}.jsonl "$dref"/test-k{2,7}.jsonl "$0" >"$out/program.sha256"
for arm in plain t1 t3 t8 d2 d7; do
    args=(0 128)
    ref="$tref/test-k0.jsonl"
    case "$arm" in
        t*) args=("${arm:1}" 128 --tether "$tether"); ref="$tref/test-k${arm:1}.jsonl" ;;
        d*) args=("${arm:1}" 128 --dflash2 "$causal"); ref="$dref/test-k${arm:1}.jsonl" ;;
    esac
    "$bin/qwen4exp_ids" "$target" "${args[@]}" <"$cases" >"$out/$arm.jsonl" 2>"$out/$arm.log" || {
        tail -10 "$out/$arm.log"
        exit 1
    }
    python3 - "$cases" "$target" "$out" "$arm" "$ref" <<'PY'
from pathlib import Path
import hashlib, json, sys
cases, target, out = map(Path, sys.argv[1:4])
arm, ref = sys.argv[4], Path(sys.argv[5])
def load(p):
    return list(map(json.loads, p.read_bytes().splitlines()))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
meta = json.loads(ref.with_suffix(".meta.json").read_text())
assert meta["manifest"] == sha(target/"MANIFEST.sha256")
assert meta["inputs"] == sha(cases) == "25fa066100e900d80d14e6316471ec9a4f78f20e3f219130bb9139cc307fe905"
cfg, *rows = load(out/f"{arm}.jsonl")
old, *baseline = load(ref)
_, *plain = load(out/"plain.jsonl")
assert cfg["tf32_override"] is None and cfg["depth"] == (0 if arm=="plain" else int(arm[1:]))
assert cfg["mtp_loaded"] is False
assert cfg["drafter"] == {"p":"none", "t":"tether-v4", "d":"dflash2"}[arm[0]]
assert all(cfg[k] == old[k] for k in ("depth","drafter","tokens_in_vocab","draft_width","chunk","seams","exl3_trunk_bf16"))
assert len(rows) == 18
for c,r,b,p in zip(load(cases),rows,baseline,plain,strict=True):
    assert c["name"] == r["name"] and len(c["ids"]) == r["prompt"]
    for key in ("tokens","name","prompt","processed","stop"):
        assert r[key] == b[key] == p[key], (arm,r["name"],key)
    if arm != "plain":
        s = r["spec"]
        assert all(s[k] == b["spec"][k] for k in ("accepted","drafted","rounds")), (arm,r["name"])
        h = s["accept_hist"]
        assert len(h) == cfg["depth"] + 1 and sum(h) == s["rounds"]
        assert sum(i*v for i,v in enumerate(h)) == s["accepted"]
        assert [e for e,_ in s["round_wall_ms"]] == [e for e,_ in b["spec"]["round_wall_ms"]]
        assert not s["adaptive"] and not s["cutoff"] and not s.get("fixed_cost")
        assert len(s["block_widths"]) == s["rounds"]
        assert all(1 <= a == b <= cfg["depth"] for a,b in s["block_widths"])
        assert sum(a for a,_ in s["block_widths"]) == s["drafted"]
print(arm, len(rows), "matching continuations, stop offsets and round boundaries")
PY
done
sha256sum --quiet -c "$out/program.sha256"
