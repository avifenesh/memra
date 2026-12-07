"""Recover all expert projection field sizes from the checkpoint publisher's original headers."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys


def analyze(headers, ledger_path):
    ledger = json.loads(ledger_path.read_bytes())
    fields = defaultdict(dict)
    pattern = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w1|w3|w2)\.(trellis|suh|svh)")
    for name, obj in ledger["objects"].items():
        raw = (headers/(name+".metadata")).read_bytes()
        assert sha256(raw).hexdigest() == obj["metadata_sha256"]
        header = json.loads(raw[8:8+struct.unpack_from("<Q",raw)[0]])
        for key, item in header.items():
            match = pattern.fullmatch(key)
            if not match:
                continue
            l,e,p,f = match.groups()
            lo,hi = item["data_offsets"]
            group = fields[int(l),int(e)]
            assert (p,f) not in group and hi > lo
            group[p,f] = hi-lo
    layouts = []
    for layer in range(48):
        rows = [tuple(tuple(fields[layer,e][part,field] for field in ("trellis","suh","svh"))
                      for part in ("w1","w3","w2")) for e in range(384)]
        assert len(set(rows)) == 1
        layouts.append(rows[0])
    assert len(fields) == 48*384 and all(len(v)==9 for v in fields.values())
    return dict(checkpoint=ledger["revision"], manifest_sha256=sha256(ledger_path.read_bytes()).hexdigest(),
                authenticated_shards=len(ledger["objects"]), experts=len(fields),
                roles=["w1_gate","w3_up","w2_down"], fields=["trellis","input_scales","output_scales"], layer_bytes=layouts)


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]),Path(sys.argv[2])), indent=2))
