"""Prompt set for the exact-cut lane: 24 cases as token ids, model card chat template, thinking on.
8 document tasks over this repo's text (2K and 8K tokens) and 4 each of chat, code, math, prose."""
import glob, json, os, re, sys
from tokenizers import Tokenizer
from jinja2 import Environment
model, repo, out = sys.argv[1:4]
tok = Tokenizer.from_file(model + '/tokenizer.json')
def raise_exception(m): raise ValueError(m)
env = Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
env.globals['raise_exception'] = raise_exception
env.filters['tojson'] = lambda x, **k: json.dumps(x, ensure_ascii=False)
# the generation tags only mark training spans; plain jinja does not know them
tpl = env.from_string(re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', open(model + '/chat_template.jinja').read()))
enc = lambda t: tok.encode(t, add_special_tokens=False).ids
def render(msg): return enc(tpl.render(messages=[{'role': 'user', 'content': msg}], add_generation_prompt=True))
def corpus(*pats):
    fs = [f for p in pats for f in sorted(glob.glob(os.path.join(repo, p)))]
    return ''.join('\n\n==== ' + os.path.relpath(f, repo) + ' ====\n' + open(f, errors='ignore').read()[:400000] for f in fs)
src = {'code': enc(corpus('crates/memra-engine/src/qwen4exp_gpu/tether.rs', 'crates/memra-spec/src/*.rs')),
       'docs': enc(corpus('docs/PERFORMANCE.md', 'docs/TESTING.md', 'docs/ONBOARDING.md')),
       'notes': enc(corpus('research/q4-ada-280-1218/README.md'))}
take = lambda n, off, k: tok.decode(src[n][off:off + k * 1024 - 200])
docs = [
 (2, 'code', 0, 'Explain what the code above does, step by step, and list three concrete risks you see.'),
 (8, 'code', 6000, 'Propose a refactoring plan for the code above, with before and after code for the most valuable change.'),
 (2, 'docs', 0, 'Summarize the document above for an engineering manager in five bullet points, then list open questions.'),
 (8, 'docs', 9000, 'Write a FAQ of eight questions and answers for a new contributor, based only on the text above.'),
 (8, 'notes', 0, 'Which of the experiments above were negative, and what do they have in common? Answer as a table and a short conclusion.'),
 (2, 'notes', 6000, 'ענה בעברית: סכם את הטקסט למעלה בחמש נקודות והסבר מה המסקנה העיקרית.'),
 (8, 'code', 16000, 'Write thorough unit tests (Rust, #[test]) for the pure functions in the code above.'),
 (2, 'docs', 20000, 'Réponds en français : que faut-il retenir de ce texte, et dans quel ordre l\'appliquer ?'),
]
short = {
 'chat': ['My sourdough comes out dense every time. What should I check first?',
          'Plan a three day trip to Lisbon for two people who like food and dislike museums.',
          'Explain the difference between a mutex and a semaphore to a junior developer.',
          'I have a job interview tomorrow and I am nervous. Help me prepare in one evening.'],
 'code': ['Write a Python function that merges overlapping intervals, with tests.',
          'Write a Go HTTP middleware that rate limits by client IP using a token bucket.',
          'Write a SQL query that finds the second highest salary per department, and explain it.',
          'Write a bash script that rotates log files older than seven days and keeps ten archives.'],
 'math': ['A tank fills in 6 hours and drains in 9 hours. Both are open. How long until it is full? Show the steps.',
          'Prove that the sum of the first n odd numbers is n squared.',
          'How many ways can 8 people sit around a round table if two of them refuse to sit together?',
          'Find all real x with x^4 - 5x^2 + 4 = 0 and explain the method.'],
 'prose': ['Write a short story about a lighthouse keeper who receives a letter addressed to someone else.',
           'Write an opening chapter for a novel set in a flooded city.',
           'Describe a market at dawn in the voice of an old fisherman.',
           'Write a letter from a scientist to her younger self.'],
}
rows = [{'name': f'doc{i}-{k}k', 'kind': 'doc', 'ids': render(take(n, off, k) + '\n\n' + q)} for i, (k, n, off, q) in enumerate(docs)]
rows += [{'name': f'{kind}{i}', 'kind': kind, 'ids': render(q)} for kind, qs in short.items() for i, q in enumerate(qs)]
with open(out, 'w') as f:
    for r in rows: f.write(json.dumps(dict(r, limit=1024)) + '\n')
print(len(rows), [len(r['ids']) for r in rows]); print(repr(tok.decode(rows[-1]['ids'], skip_special_tokens=False)[-120:]))
