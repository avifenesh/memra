"""One pass over the prompt set against a running memra-server: streamed /v1/completions with token
ids, one request at a time. Appends one JSON line per request: decode time from the first to the
last streamed packet, tokens, the server's spec counters, and the text hash."""
import argparse, hashlib, json, time, urllib.request
p = argparse.ArgumentParser()
p.add_argument('--url', default='http://127.0.0.1:19571'); p.add_argument('--cases', required=True)
p.add_argument('--out', required=True); p.add_argument('--arm', required=True)
p.add_argument('--seed', type=int, default=1); p.add_argument('--greedy', action='store_true')
p.add_argument('--limit', type=int, default=0); p.add_argument('--only', default='')
p.add_argument('--text', action='store_true')
p.add_argument('--no-think', action='store_true')
a = p.parse_args()
cases = [json.loads(l) for l in open(a.cases)]
if a.only: cases = [c for c in cases if c['kind'] in a.only.split(',')]
tot = [0, 0.0, 0, 0, 0]
for i, c in enumerate(cases):
    body = dict(model='qwen4', prompt_ids=c['ids'], max_tokens=a.limit or c['limit'], stream=True,
                stream_options={'include_usage': True}, seed=a.seed * 1000 + i,
                cache_salt=hashlib.sha256(f'{a.arm}{a.seed}{i}{time.time()}'.encode()).hexdigest())
    body.update(dict(temperature=0) if a.greedy else dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0))
    req = urllib.request.Request(a.url + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); first = last = None; text = []; usage = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b'data:'): continue
            d = line[5:].strip()
            if d == b'[DONE]': break
            d = json.loads(d)
            if 'error' in d: raise SystemExit(f'{c["name"]}: {d["error"]}')
            usage = d.get('usage') or usage
            for ch in d.get('choices', []):
                if ch.get('text'):
                    last = time.time(); first = first or last; text.append(ch['text'])
    n = usage['completion_tokens']; s = usage.get('spec') or {}
    text = ''.join(text)
    row = dict(arm=a.arm, seed=a.seed, name=c['name'], kind=c['kind'], greedy=a.greedy, n=n, ttft=first - t0,
               decode_s=last - first, spec=s, sha=hashlib.sha256(text.encode()).hexdigest())
    if a.text: row['text'] = text
    open(a.out, 'a').write(json.dumps(row, ensure_ascii=False) + '\n')
    for j, v in enumerate((n, last - first, s.get('accepted', 0), s.get('drafted', 0), s.get('rounds', 0))): tot[j] += v
n, t, acc, dr, rd = tot
print(f'{a.arm} seed {a.seed}: {n} tokens {n / t:.1f} tok/s, tokens/round {n / max(rd, 1):.3f}, drafted/round {dr / max(rd, 1):.2f}, accepted/drafted {acc / max(dr, 1):.3f}, ms/round {1000 * t / max(rd, 1):.2f}', flush=True)
