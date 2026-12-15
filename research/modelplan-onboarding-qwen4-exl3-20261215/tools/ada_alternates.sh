#!/usr/bin/env bash
# One board, official token IDs, fresh engine per arm. Keep unsuccessful arms.
set -euo pipefail
engine=${1:?ninfer-all or qengine}
models=${2:?model root}
kit=${3:?directory with the builds}
out=${4:?new receipt directory}
py=${PYTHON:-.venv/bin/python}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
tok=$models/drinkme-q4-24gb/tokenizer.json
mkdir "$out"
sha256sum scripts/ada_{bench,compare,native,campaign}.py "$0" "$tok" \
    inputs/{panel.npz,choice.ids,panel.ids,cases.json,extended.jsonl,short-retrieval.jsonl} \
    math1024/math.jsonl warmed/{cases.json,speed.jsonl} >"$out/program.sha256"
case "$engine" in
    ninfer-all)
        bin=$kit/ni-all-deb13
        base=$models/wavecut/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
        attached=$models/wavecut/dflash2.ninfer
        export NINFER_TABLE=$models/wavecut-table/Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer
        sha256sum "$bin/ninfer_all_ids" "$bin/ninfer_all_panel" >>"$out/program.sha256"
        grep -q '^69ca53628e6fb3bf3acb513647ad2734eb87847ec164d36f864a8c05cb51856c  ' "$out/program.sha256"
        grep -q '^bdcd46056e2f6331df029d03b67606159c6e2b6090245dd2c97df1820db82c8c  ' "$out/program.sha256"
        "$py" - "$attached" <<'PY'
import hashlib, json, sys
path = sys.argv[1]
with open(path+".conversion.json") as f:
    report = json.load(f)
with open(path,"rb") as f:
    if (hashlib.file_digest(f,"sha256").hexdigest() != report["file_sha256"]
        or min(report[k] for k in ("base_objects_verified","dflash2_objects_verified","dflash2_bindings")) < 1):
        raise ValueError("DFlash2 attachment verification failed")
print(report["file_sha256"], report["artifact_id"], flush=True)
PY
        ;;
    qengine)
        repo=$kit/qengine-240
        base=$models/qengine-kf4
        export FLASH_MAX_SEQS=1 QE_FETCH_ASSETS=0 FLASH_DFLASH=0
        export FLASH_DFLASH_MODEL=$models/dflash2/model.safetensors
        sha256sum "$repo/build-89/libqflash_q35.so" "$FLASH_DFLASH_MODEL" scripts/ada_qengine.py >>"$out/program.sha256"
        grep -q '^324f94ad52e79fd108ef08720b40faff04651fff784e70e44539693cbe168eb6  ' "$out/program.sha256"
        ;;
    *) exit 2 ;;
esac
exec 7>/tmp/memra-gpu.lock
flock -w 43200 7
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >"$out/device.csv"
run() {
    local name=$1
    shift
    if (set -e; "$@") >"$out/$name.log" 2>&1; then
        printf '%s\tok\n' "$name" |tee -a "$out/status.tsv"
        tail -3 "$out/$name.log"
    else
        printf '%s\tfailed\n' "$name" |tee -a "$out/status.tsv"
        tail -10 "$out/$name.log"
        return 1
    fi
}
generate() {
    local suite=$1 arm=$2 depth=$3 root=inputs model=$base raw
    if [[ $suite == speed ]]; then root=warmed; fi
    if [[ $suite == math ]]; then root=math1024; fi
    if [[ $engine == ninfer-all ]]; then
        if [[ $arm == dflash ]]; then model=$attached; fi
        "$py" scripts/ada_campaign.py ninfer "$model" "$out/$arm" --bin "$bin/ninfer_all_ids" \
            --tokenizer "$tok" --inputs "$root" --suite "$suite" --depths "$depth" || return 1
    else
        case "$arm" in
            dflash) export FLASH_DFLASH=1 ;;
            fixed) export FLASH_DFLASH=1 FLASH_DFLASH_MODE=1 FLASH_DFLASH_ADAPT=0 FLASH_DFLASH_B=6 FLASH_LOOKUP=0 ;;
        esac
        mkdir -p "$out/$arm" || return 1
        raw=$out/$arm/$suite-k$depth.jsonl
        "$py" scripts/ada_qengine.py "$repo" "$base" "$root/$suite.jsonl" "$raw" --depth "$depth" || return 1
        if [[ $arm == dflash || $arm == fixed ]]; then
            if ! grep -qF '[flash] DFlash2 drafter:' "$out/$arm.log" || grep -qF 'MTP drafts only' "$out/$arm.log"; then
                echo 'DFlash2 load not confirmed'
                return 1
            fi
        fi
        "$py" scripts/ada_native.py --inputs "$root" --suite "$suite" --tokenizer "$tok" "$raw" || return 1
    fi
}
capture() {
    local suite=$1 flag=--dump scratch=$out/$1.f32
    if [[ $suite == choice ]]; then flag=--choice-dump; fi
    if [[ $engine == ninfer-all ]]; then
        "$bin/ninfer_all_panel" "$base" "inputs/$suite.ids" "$scratch" || return 1
    else
        "$py" scripts/ada_qengine.py "$repo" "$base" "inputs/$suite.ids" "$scratch" || return 1
    fi
    sha256sum "$scratch" >>"$out/dumps.sha256" || return 1
    "$py" scripts/ada_bench.py "$out/$suite.jsonl" "$flag" "$scratch" || return 1
    "$py" - "$out/$suite.jsonl" "$suite" <<'PY' || return 1
import json, sys
rows = list(map(json.loads, open(sys.argv[1])))
k = sys.argv[2]
if rows[0]["kind"] != "config" or rows[-1] != {"kind":"complete"}:
    raise ValueError("incomplete receipt")
rows = rows[1:-1]
if len(rows) != {"choice":120,"panel":288}[k] or any(r["kind"] != k for r in rows):
    raise ValueError("incorrect row set")
if k == "choice":
    print("correct",sum(r["correct"] for r in rows))
else:
    print("tail KL",sum(r["kl_tail"] for r in rows)/len(rows),"top1",sum(r["top1"] for r in rows))
PY
    rm "$scratch"
}
run plain generate speed plain 0
if [[ $engine == qengine ]]; then
    run mtp generate speed mtp 2 || true
    depth=2
else
    depth=4
fi
run dflash generate speed dflash "$depth" || true
if [[ $engine == qengine ]]; then
    run fixed generate speed fixed 2 || true
fi
for suite in math extended short-retrieval; do
    run "$suite" generate "$suite" plain 0 || true
done
run choice capture choice && run panel capture panel || true
run matched "$py" scripts/ada_compare.py runs/ni-warm/speed-k0.decoded.jsonl "$out"/*/speed-*.decoded.jsonl
for arm in "$out"/{mtp,dflash,fixed}/speed-k?.jsonl; do
    [[ -f $arm ]] || continue
    run "$(basename "$(dirname "$arm")")-parity" env PYTHONPATH=scripts "$py" -c \
        'import sys,pathlib,ada_campaign;ada_campaign.compare(*map(pathlib.Path,sys.argv[1:]))' "$out/plain/speed-k0.jsonl" "$arm" || true
done
if grep -q 'failed' "$out/status.tsv"; then exit 1; fi
