#!/usr/bin/env python3
"""Per-layer error vs the transformers golden: 4090 (sm_89) gate receipt against the 5090 (sm_120a) defaults-24g receipt.
usage: cmphidden.py <ada.tsv> <5090.tsv>"""
import sys, csv
def load(p):
    rows = {}
    for r in csv.reader(open(p), delimiter='\t'):
        if not r or r[0].startswith('#') or len(r) < 6: continue
        try: rows[r[0]] = [float(x) for x in r[3:7]]
        except ValueError: continue
    return rows
a, b = load(sys.argv[1]), load(sys.argv[2])
print(f'{"record":12s} {"max_abs 4090":>13s} {"max_abs 5090":>13s} {"mean_abs 4090":>14s} {"mean_abs 5090":>14s} ratio_mean')
worst = 0
for k in a:
    if k not in b: continue
    r = a[k][2] / b[k][2] if b[k][2] else float('nan'); worst = max(worst, r)
    print(f'{k:12s} {a[k][0]:13.4e} {b[k][0]:13.4e} {a[k][2]:14.4e} {b[k][2]:14.4e} {r:9.3f}')
print(f'worst mean-abs ratio 4090/5090: {worst:.3f} over {len([k for k in a if k in b])} records')
