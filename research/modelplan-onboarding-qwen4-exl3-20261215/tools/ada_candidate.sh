#!/usr/bin/env bash
# Run after delta staging. Keep fit failures and continue with independent arms.
set -euo pipefail
base=${1:?published checkpoint}
ck=${2:?candidate}
bin=${3:?directory with qwen4exp_ids and qwen4exp_real_gate}
server=${4:?memra-server binary}
out=${5:?fresh output directory}
export PYTHON=${PYTHON:-.venv/bin/python} PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
mkdir "$out"
exec 7>/tmp/memra-gpu.lock
flock -w 43200 7
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 4090' ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
"$PYTHON" scripts/ada_link.py "$base" "$ck" > "$out/verified.txt"
tail -1 "$out/verified.txt"
sha256sum "$bin"/{qwen4exp_ids,qwen4exp_real_gate} "$server" "$ck/MANIFEST.sha256" \
    scripts/ada_{bench,campaign,http,native}.py inputs/{panel.npz,choice.ids,cases.json} \
    warmed/{speed.jsonl,cases.json} math1024/math.jsonl edges-v2/test.jsonl > "$out/program.sha256"
errors=0
arm() {
    local name=$1
    shift
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if "$@" >"$out/$name.log" 2>&1; then
        tail -4 "$out/$name.log"
        printf '%s\tok\n' "$name" >> "$out/status.tsv"
    else
        errors=$((errors+1))
        printf '%s\tfailed\n' "$name" >> "$out/status.tsv"
        tail -12 "$out/$name.log"
        nvidia-smi >"$out/$name.failure.txt"
    fi
}
native() {
    "$PYTHON" scripts/ada_campaign.py memra "$ck" "$out/$1" --bin "$bin/qwen4exp_ids" --chunk 128 "${@:2}"
}
oracle() {
    "$PYTHON" scripts/ada_campaign.py exl "$ck" "$out/$1" --chunk 1024 --context 16384 "${@:2}"
}
arm speed native speed --inputs warmed --graph --depths 0 2 3
arm exl-speed oracle exl-speed --inputs warmed --depths 0 2
arm fidelity bash scripts/ada_fidelity.sh "$ck" "$bin/qwen4exp_real_gate" "$out/fidelity"
arm http env MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,ngprefetch \
    "$PYTHON" scripts/ada_http.py "$server" "$ck" "$out/served" --tasks extended,long
arm math native math --suite math --inputs math1024 --depths 0
arm exl-math oracle exl-math --suite math --inputs math1024 --depths 0
arm edges native edges --suite test --inputs edges-v2 --graph --depths 0 2 3 8
arm extended native extended --suite extended --depths 0 2
arm retrieval native retrieval --suite short-retrieval --depths 0
arm exl-fidelity "$PYTHON" scripts/ada_bench.py "$out/exl-fidelity.jsonl" --model "$ck" \
    --context 16384 --chunk 1024 --tasks extended,long,choice,panel
arm exl-q8 oracle exl-q8 --inputs warmed --kv 8 --depths 0 2
cat "$out/status.tsv"
exit "$errors"
