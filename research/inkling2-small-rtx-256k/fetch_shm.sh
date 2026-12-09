#!/bin/bash
set -euo pipefail
mkdir -p /dev/shm/mel-3.17bpw
cd /data/models/mel-3.17bpw
[ -L blobs ] && rm blobs
mkdir -p blobs
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
which hf || pip install -q -U huggingface_hub hf_transfer
for i in 25 26 27 28 29; do
  [ -s /dev/shm/mel-3.17bpw/model-000$i.safetensors ] || hf download mel-bw/Inkling-2-Small-EXL3-3.17bpw model-000$i.safetensors --revision 16555f40a5860090da898f1bafec667a271fc402 --local-dir /dev/shm/mel-3.17bpw
done
mountpoint -q /data/models/mel-3.17bpw/blobs || sudo mount --bind /dev/shm/mel-3.17bpw /data/models/mel-3.17bpw/blobs
ls -la /data/models/mel-3.17bpw/blobs
echo FETCH_DONE
