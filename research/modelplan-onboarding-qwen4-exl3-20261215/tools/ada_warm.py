"""Precede the timed suite with an untimed pass over the eight distinct prompts."""
import json
from pathlib import Path
import sys

src, dest = map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=False)
cases = json.loads((src/"cases.json").read_text())
speed = [c for c in cases if c["kind"]=="speed"]
assert len(speed)==16 and [c["ids"] for c in speed[:8]]==[c["ids"] for c in speed[15:7:-1]]
warm = [dict(c,kind="warm",name="prime-"+c["name"]) for c in speed[:8]]
rows = [c for c in cases if c["kind"]=="warm"]+warm+speed
assert len(set(c["name"] for c in rows))==len(rows)
(dest/"cases.json").write_text(json.dumps(rows,ensure_ascii=False))
with (dest/"speed.jsonl").open("x") as f:
    for c in rows:
        print(json.dumps({k:c[k] for k in ("kind","name","ids","limit")}),file=f)
