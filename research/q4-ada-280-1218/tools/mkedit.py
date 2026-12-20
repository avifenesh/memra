"""Copy-heavy agentic set: a real source file (~1-3K tokens) and an edit instruction whose answer
reproduces most of the file. Thinking on, rendered with the model's template (token ids)."""
import json, sys, glob, random
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/exl3-24gb')
random.seed(20261220)
files = [f for f in sorted(glob.glob('memra/crates/memra-engine/src/**/*.rs', recursive=True)) if 3000 < len(open(f, errors='replace').read()) < 12000]
random.shuffle(files)
asks = ['Return the complete file with every comment line removed. Output only the code.',
        'Return the complete file unchanged except that every occurrence of the word "Engine" in identifiers becomes "Device". Output the whole file.',
        'Add a one-line doc comment above every function that lacks one, and return the complete updated file.',
        'Rename every local variable named e to engine and return the full file.']
out = open(sys.argv[1], 'w'); n = 0
for f in files[:12]:
    src = open(f, errors='replace').read()
    q = asks[n % len(asks)]
    msg = f'File {f.split("/")[-1]}:\n\n```rust\n{src}\n```\n\n{q}'
    ids = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, tokenize=True)
    if hasattr(ids, 'keys'):
        ids = ids['input_ids']
    out.write(json.dumps({'name': f'edit{n}', 'ids': list(map(int, ids)), 'limit': 1024}) + '\n'); n += 1
out.close(); print('wrote', n)
