import json, glob, os, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/exl3-24gb')
def corpus(patterns):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(p, recursive=True)):
            out.append('\n\n==== ' + os.path.relpath(f, 'memra') + ' ====\n' + open(f, errors='ignore').read())
    return ''.join(out)
src = {
  'code_a': corpus(['memra/crates/memra-engine/src/qwen4exp_gpu/*.rs']),
  'code_b': corpus(['memra/crates/memra-engine/src/dflash.rs']),
  'docs': corpus(['memra/docs/*.md']),
  'notes': corpus(['memra/research/q4-ada-280-1218/README.md', 'memra/research/q4-ada-280-1218/tools/README.md']),
}
def take(name, off_tokens, n_tokens):
    ids = tok(src[name], add_special_tokens=False)['input_ids']
    ids = (ids * 4)[off_tokens:off_tokens + n_tokens]
    return tok.decode(ids)
tasks = [
  (2, 'code_a', 0, 'Explain what the code above does, step by step, and list three concrete bugs or risks you see, with line references.'),
  (8, 'code_a', 3000, 'Propose a refactoring plan for the code above. Give concrete before/after code for the two most valuable changes.'),
  (2, 'docs', 0, 'Summarize the document above for an engineering manager in five bullet points, then list open questions.'),
  (8, 'docs', 9000, 'Write a FAQ of eight questions and answers that a new contributor would need, based only on the text above.'),
  (8, 'notes', 0, 'Which of the experiments above were negative, and what is the common reason? Answer as a table, then a short conclusion.'),
  (2, 'docs', 20000, 'You are a coding agent with shell access. Output a JSON list of shell commands (with a one-line reason each) to build, test and benchmark what is described above.'),
  (2, 'code_b', 0, 'Réponds en français : explique ce que fait ce code et comment il pourrait être accéléré.'),
  (8, 'code_b', 5000, 'Ответь по-русски: подробно объясни, как работает этот код, и предложи три улучшения.'),
  (2, 'notes', 6000, 'ענה בעברית: סכם את הטקסט למעלה בחמש נקודות והסבר מה המסקנה העיקרית.'),
  (8, 'code_a', 12000, 'Write thorough unit tests (Rust, #[test]) for the pure functions in the code above. Include edge cases.'),
  (2, 'notes', 12000, 'Rewrite the section above as a short technical blog post with a title and three subheadings.'),
  (8, 'code_b', 15000, 'Review the code above for performance issues on a GPU inference path. Rank them by expected impact.'),
]
chat = [json.loads(l) for l in open('chat24.jsonl')]
short = []
exec(open('mkids24.py').read().split('prompts = ')[1].split('with open')[0].join(['prompts = ', '']) if False else '')
mk = open('mkids24.py').read()
prompts = eval(mk[mk.index('prompts = [') + len('prompts = '):mk.index('\nwith open')])
out = open(sys.argv[1], 'w')
for i, (k, name, off, q) in enumerate(tasks):
    body = take(name, off, k * 1024 - 200)
    msg = body + '\n\n' + q
    ids = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, tokenize=True)
    if not isinstance(ids, list): ids = ids['input_ids']
    out.write(json.dumps({'name': f'doc{i}-{k}k', 'ids': list(map(int, ids)), 'limit': 1024}) + '\n')
for i, p in enumerate(prompts[:12]):
    ids = tok.apply_chat_template([{'role': 'user', 'content': p}], add_generation_prompt=True, tokenize=True)
    if not isinstance(ids, list): ids = ids['input_ids']
    out.write(json.dumps({'name': f'chat{i}', 'ids': list(map(int, ids)), 'limit': 1024}) + '\n')
out.close()
r = [json.loads(l) for l in open(sys.argv[1])]
print(len(r), 'cases; prompt tokens', [len(x['ids']) for x in r])
print('tail of a rendered prompt:', repr(tok.decode(r[12]['ids'][-12:])))
