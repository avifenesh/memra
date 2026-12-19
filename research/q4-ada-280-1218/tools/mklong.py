import json, glob, os
from tokenizers import Tokenizer
tok = Tokenizer.from_file('models/exl3-24gb/tokenizer.json')
row = json.loads(open('best24.jsonl').readline())
pre, suf = row['ids'][:16], row['ids'][-7:]
files = sorted(glob.glob('memra/crates/memra-engine/src/**/*.rs', recursive=True)) + sorted(glob.glob('memra/docs/*.md'))
body, n = [], 0
for f in files:
    t = open(f, errors='ignore').read()
    ids = tok.encode('\n\n// ==== ' + os.path.relpath(f, 'memra') + ' ====\n' + t).ids
    body.extend(ids); n = len(body)
    if n > 260000: break
q = tok.encode('\n\nQuestion: Based on the code above, explain step by step how speculative verification works in this engine, which kernels it launches, and what could make it faster.').ids
plain, spec = open('long_plain.jsonl', 'w'), open('long_spec.jsonl', 'w')
for k in (8, 32, 64, 128, 192):
    target = k * 1024 - len(pre) - len(suf) - len(q)
    ids = pre + body[:target] + q + suf
    base = {'ids': ids, 'limit': 256, 'name': f'ctx{k}k', 'kind': 'long'}
    plain.write(json.dumps(base) + '\n')
    s = dict(base); s.update({'verify_conv': True, 'verify_glu': True, 'draft_graph': True, 'verify_graph': True, 'cutoff': 0.3})
    spec.write(json.dumps(s) + '\n')
    print(k, len(ids))
