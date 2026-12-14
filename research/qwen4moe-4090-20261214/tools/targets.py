#!/usr/bin/env python3
"""Targets for qwen4_moe single-stream decode on the RTX 4090: rooflines per dense precision, spec-decode
multipliers, and the published specialist bar (NInfer-4090, jgamboa/Qwen4-35B-A3B-NInfer-4090 card, fetched 2026-12-14).
Model sizes from budget.py (checkpoint headers); bandwidth measured on hw-4090-1214."""
BW = 959e9
experts_tok = 0.566e9      # 8 routed of 256 x 40 layers, NVFP4 (budget.py)
dense_bf16 = 3.616e9; head_bf16 = 1.017e9
for name, dense, head in [('BF16 dense + BF16 head', dense_bf16, head_bf16),
                          ('BF16 dense + int8 head', dense_bf16, head_bf16/2),
                          ('Q8_0 dense (8.5 b) + Q8 head', dense_bf16*8.5/16, head_bf16*8.5/16),
                          ('Q6 dense + Q6 head', dense_bf16*6.5625/16, head_bf16*6.5625/16)]:
    b = experts_tok + dense + head
    print(f'{name:30s} {b/1e9:5.2f} GB/token  roofline {BW/b:6.0f} tok/s  at 85% of roofline {0.85*BW/b:6.0f}')
# speculative: cycle cost ~ dense+head once (shared over k+1 rows) + experts per row (distinct experts grow ~ with rows)
print('\nspec decode estimate (verify k+1 rows; dense/head read once; experts read per row, worst case no overlap):')
for name, dense, head in [('BF16', dense_bf16, head_bf16), ('Q8', dense_bf16*8.5/16, head_bf16*8.5/16)]:
    for k, acc in [(1, 1.8), (2, 2.4), (3, 2.8)]:   # accepted tokens per cycle incl. bonus; MTP-class guesses, to be measured
        cyc = dense + head + experts_tok*(k+1) + 0.05e9*k   # + draft head cost guess
        print(f'  {name:4s} k={k} accepted/cycle {acc}: {acc*BW/cyc:6.0f} tok/s roofline-bound')
print('\npublished NInfer-4090 bar (greedy, KV fp8): plain 273 (dense Q8) / 300 (dense Q5/Q6); MTP3 chat 298-302; MTP3+ngram chain 632 (8K code edit)')
