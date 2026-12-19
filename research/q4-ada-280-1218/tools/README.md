# Bench tools for the q4-ada-280-1218 lane

Scripts used on the RTX 4090 box (`~/q4`), kept here so they outlive the box.

- `idsum.py`: decode rate, tokens per round, draft and verify ms per round from `qwen4exp_ids` JSONL.
- `lsum.py`: per-case TTFT, prefill rate, decode rate and free memory for long-context runs.
- `mklong.py`: builds 8K to 192K chat prompts from memra's own source and docs (needs `tokenizers<1`).
- `kl.py`: teacher-forced KL / top-1 between two score-mode logit dumps.
- `blong2.sh`, `bld.sh`, `blt2.sh`: long-context ladders (plain and Tether, chunked prefill 512).
- `bdkl3.sh`: 8-row against 512-row prefill KL (item 35).
- `gaps2.py`, `big3.py`, `ex.py`: nsys trace breakdowns (idle gaps, kernel shapes, expert kernels).
