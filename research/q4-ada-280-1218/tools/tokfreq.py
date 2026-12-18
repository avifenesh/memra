import json, sys, glob, collections
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
cnt = collections.Counter(); langs = collections.Counter(); n = 0
texts = []
for f in sys.argv[3:]:
    for l in open(f):
        try: d = json.loads(l)
        except Exception: continue
        for m in d.get('messages', []):
            if m.get('role') == 'assistant' and m.get('content'):
                texts.append(m['content']); langs[d.get('lang')] += 1
B = 512
for i in range(0, len(texts), B):
    for ids in tok(texts[i:i+B], add_special_tokens=False)['input_ids']:
        cnt.update(ids); n += len(ids)
V = 248320; TAIL = 248077
blk = collections.Counter()
for t, c in cnt.items(): blk[t // 128] += c
order = [b for b, _ in blk.most_common() if (b + 1) * 128 <= TAIL]
cum = 0; marks = {}
for k, b in enumerate(order, 1):
    cum += blk[b]
    for p in (0.95, 0.98, 0.99, 0.995, 0.999):
        if p not in marks and cum / n >= p: marks[p] = k
tok_order = [t for t, _ in cnt.most_common() if t < TAIL]
cum = 0; tmarks = {}
for k, t in enumerate(tok_order, 1):
    cum += cnt[t]
    for p in (0.95, 0.98, 0.99, 0.995, 0.999):
        if p not in tmarks and cum / n >= p: tmarks[p] = k
for N in (16384, 24576, 32768, 49152, 65536, 98304):
    print(f'top {N} tokens cover {sum(cnt[t] for t in tok_order[:N]) / n * 100:.3f}%')
print('token marks', tmarks)
open(sys.argv[2] + '.tokens', 'w').write(' '.join(map(str, tok_order)))
json.dump({'tokens': n, 'texts': len(texts), 'langs': langs.most_common(12), 'distinct': len(cnt), 'marks': marks, 'order': order}, open(sys.argv[2], 'w'))
print('tokens', n, 'texts', len(texts), 'distinct', len(cnt), 'langs', langs.most_common(8))
for p, k in sorted(marks.items()): print(f'coverage {p}: {k} blocks = {k*128} ids ({k*128/V*100:.1f}% of vocab)')
