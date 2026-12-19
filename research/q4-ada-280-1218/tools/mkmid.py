import json, glob, os
from tokenizers import Tokenizer
tok = Tokenizer.from_file('models/exl3-24gb/tokenizer.json')
row = json.loads(open('best24.jsonl').readline())
pre, suf = row['ids'][:16], row['ids'][-7:]
def corpus(patterns):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(p, recursive=True)):
            t = open(f, errors='ignore').read()
            out.extend(tok.encode('\n\n==== ' + os.path.relpath(f, 'memra') + ' ====\n' + t).ids)
    return out
code_a = corpus(['memra/crates/memra-engine/src/qwen4exp_gpu/*.rs'])
code_b = corpus(['memra/crates/memra-engine/src/dflash.rs'])
docs = corpus(['memra/docs/*.md'])
notes = corpus(['memra/research/q4-ada-280-1218/README.md', 'memra/research/q4-ada-280-1218/tools/README.md'])
tasks = [
  (2, code_a, 0, 'Explain what the code above does, step by step, and list three concrete bugs or risks you see, with line references.'),
  (8, code_a, 3000, 'Propose a refactoring plan for the code above. Give concrete before/after code for the two most valuable changes.'),
  (2, docs, 0, 'Summarize the document above for an engineering manager in five bullet points, then list open questions.'),
  (8, docs, 9000, 'Write a FAQ of eight questions and answers that a new contributor would need, based only on the text above.'),
  (8, notes, 0, 'Which of the experiments above were negative, and what is the common reason? Answer as a table, then a short conclusion.'),
  (2, docs, 20000, 'You are a coding agent with shell access. Output a JSON list of shell commands (with a one-line reason each) to build, test and benchmark what is described above.'),
  (2, code_b, 0, 'Réponds en français : explique ce que fait ce code et comment il pourrait être accéléré.'),
  (8, code_b, 5000, 'Ответь по-русски: подробно объясни, как работает этот код, и предложи три улучшения.'),
  (2, notes, 6000, 'ענה בעברית: סכם את הטקסט למעלה בחמש נקודות והסבר מה המסקנה העיקרית.'),
  (8, code_a, 12000, 'Write thorough unit tests (Rust, #[test]) for the pure functions in the code above. Include edge cases.'),
  (2, notes, 12000, 'Rewrite the section above as a short technical blog post with a title and three subheadings.'),
  (8, code_b, 15000, 'Review the code above for performance issues on a GPU inference path. Rank them by expected impact.'),
]
plain, spec = open('mid_plain.jsonl', 'w'), open('mid_d2.jsonl', 'w')
tspec = open('mid_tether.jsonl', 'w')
for i, (k, src, off, q) in enumerate(tasks):
    qi = tok.encode('\n\n' + q).ids
    target = k * 1024 - len(pre) - len(suf) - len(qi)
    body = (src * 4)[off:off + target]
    ids = pre + body + qi + suf
    base = {'ids': ids, 'limit': 512, 'name': f'mid{i}-{k}k'}
    plain.write(json.dumps(base) + '\n')
    d = dict(base); d.update(verify_conv=True, verify_glu=True, verify_graph=True, cutoff=0.5); spec.write(json.dumps(d) + '\n')
    t = dict(base); t.update(verify_conv=True, verify_glu=True, draft_graph=True, verify_graph=True, cutoff=0.3); tspec.write(json.dumps(t) + '\n')
    print(i, k, len(ids))
