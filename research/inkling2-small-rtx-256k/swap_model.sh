#!/bin/bash
set -euo pipefail
B=/data/workspace/bench
mkdir -p $B/mel-meta
cd /data/models/mel-3.17bpw
cp -a semantic-source config.json chat_template.jinja processor_config.json special_tokens_map.json tokenizer_config.json tokenizer.json model.safetensors.index.json $B/mel-meta/ 2>/dev/null || true
ls $B/mel-meta
sudo umount /data/models/mel-3.17bpw/blobs || true
rm -rf /dev/shm/mel-3.17bpw
rm -rf /data/models/mel-3.17bpw
df -h /data | tail -1
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
hf download Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw --exclude "assets/*" --local-dir /data/models/mia-2.35bpw
cp -a $B/mel-meta/semantic-source /data/models/mia-2.35bpw/semantic-source
du -sh /data/models/mia-2.35bpw; df -h /data | tail -1
echo SWAP_DONE
