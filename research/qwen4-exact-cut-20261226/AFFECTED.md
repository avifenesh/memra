# Recorded numbers that used the old cut

The route: a sampled request (temperature above 0) on the Qwen4 server route or its probe, drafted by
DFlash2 or Tether with `MEMRA_Q4E_SPEC_RS` on and a cutoff above 0. It exists since f2925f7199
(2026-12-20). No release tag contains it. The 4090 recipe built `bef446ae26`, which does, until 2026-12-27; it now builds
`96c6e0042e`, which has the fix.

These runs measured the speed of a sampler whose output leaned towards the drafter's likely tokens.
The numbers stand as recorded. Since 2026-12-27 `README.md`, the 4090 page, the two FLAGS rows and the 4090 notes say so where
they appear. No RTX 4090 has run the fixed code, so none of them has a replacement.

| Where | Numbers | Settings |
|---|---|---|
| `README.md`, Qwen4 4090 entry | math 400, code 291, chat 247, prose 235 tok/s | fine-tuned DFlash2, cutoff 0.6 |
| `docs/models/qwen4-35b-a3b-4090.md`, Numbers table | Tether 309 to 314, 251 to 263, 219 to 224, 214 to 218 | cutoff 0.3 |
| same | DFlash2 published 390 to 399, 282 to 291, 242 to 244, 230 to 235 | cutoff 0.3 |
| same | DFlash2 fine-tuned 395 to 400, 277 to 291, 241 to 247, 229 to 235 | cutoff 0.6 |
| same | edits 336 tok/s (lookup rounds are exact, the drafter rounds between them were not) | cutoff 0.3 |
| same, last paragraph | the sentence that sampled output "follows the target's distribution" | served cutoffs |
| Hugging Face card `Avifenesh/Qwen4-35B-A3B-Dflash2-agentic`, Results | both drafter columns | cutoffs 0.3 and 0.6 |
| `docs/FLAGS.md`, `MEMRA_Q4E_PROPOSAL_TOP_P` | 252.7 to 256.5 and 229.2 to 232.6 tok/s | cutoffs 0.3 and 0.2 |
| `docs/FLAGS.md`, `MEMRA_Q4E_D2_LOOKUP` | 313 to 336 tok/s | cutoff 0.3 |
| `research/q4-ada-280-1218/README.md` item 53 | soft drafts at cutoffs above 0: DFlash2 249.3 to 264.0, Tether 228.9 tok/s | seed 1; its sample-match rates (244.8 to 247.8, 223.5) and cutoff 0 (185.1) are clean |
| same, items 55 and 56 | Tether cutoff sweep 225.0 to 233.0; three seeds, Tether 223.9 to 233.0, DFlash2 249.2 to 262.9 | cutoffs 0.2 to 0.5 |
| same, item 58 | server rate 260.3 tok/s (docs 249.3, chat 271.8) | DFlash2 |
| same, items 61, 62, 65, 68 | rounds per second before and after an engine change on the sampled set | the rate is affected, the engine gains compare like with like |
| same, items 64 and 69 | 256K decode 229.5 and 211.5 tok/s | DFlash2, sampled |
| same, items 66 and 67 | proposal nucleus sweep, final table (Tether 230.3 to 234.1, DFlash2 253.3 to 256.4) | cutoffs 0.2 and 0.3 |
| same, item 70 | 313.3, 346.4, 335.6 and the seed pairs from 240.1 to 259.0 | DFlash2, cutoff 0.3 |
| same, item 72 | per-domain table, both DFlash2 columns and Tether, agent turns included | cutoffs 0.3 and 0.6 |
| same, item 73 | round profile and threshold sweep of the served drafter | cutoff 0.6; kernel times stand, the token rates do not |
| merged pull requests memra#1424, #1427 and #1429 | the sampled decode rates in their descriptions | cutoffs 0.3 and 0.6 |
| `MEMRA_Q4E_SPEC_RS` on by default | chosen on item 53: soft drafts 264.0 against sample-match 247.8 tok/s. Measured again on the fixed code, on an RTX 5090 Laptop GPU: +2.0% [+0.1, +4.1], two seeds at +4.0% and +0.1%, so inconclusive to slightly positive | cutoffs 0.3 and 0.5 |
| the default cutoffs themselves | Tether 0.2, DFlash2 0.3, recipe 0.6 | tuned on these runs, kept ([decision](../../docs/decisions/QWEN4-SAMPLED-CUT.md)) |

Not affected: rates without a drafter, greedy runs (the notes were greedy up to item 52, and every
greedy check after it), time to first token and prefill (items 54, 57, 59, 63), runs at cutoff 0 or with `MEMRA_Q4E_SPEC_RS=0`, and the
drafter cards' numbers from other engines.
