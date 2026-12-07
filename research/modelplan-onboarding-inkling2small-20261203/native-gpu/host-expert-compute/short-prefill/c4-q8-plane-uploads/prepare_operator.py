"""Seal two four-expert banks from verified checkpoint fields and the native activation."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


def sha(raw):
    return sha256(raw).hexdigest()


def prepare(manifest, source, native, out):
    record = json.loads(manifest.read_bytes())
    assert record["revision"] == "16555f40a5860090da898f1bafec667a271fc402"
    spec = record["fields"]
    summaries = {}
    for layer, ids, bits in ((0,(4,21,53,65),3),(40,(12,111,167,322),4)):
        name = f"layer{layer}.bin"
        digest = sha256()
        fields = []
        with (out/name).open("wb") as bank:
            for expert in ids:
                for role in ("w1","w3","w2"):
                    for field in ("trellis","suh","svh","mul1"):
                        key = f"model.llm.layers.{layer}.mlp.experts.{expert}.{role}.{field}"
                        entry = spec[key]
                        with (source/entry["file"]).open("rb") as shard:
                            header_size = struct.unpack("<Q", shard.read(8))[0]
                            header = json.loads(shard.read(header_size))
                            low,high = header[key]["data_offsets"]
                            assert 8+header_size+low == entry["offset"] and high-low == entry["bytes"]
                            shard.seek(entry["offset"])
                            data = shard.read(high-low)
                        assert sha(data) == entry["sha256"]
                        if field == "mul1":
                            assert struct.unpack("<I",data)[0] == 0x83dcd12d
                            continue
                        expected = {"trellis":4608*2304*bits//8,
                                    "suh":4608 if role=="w2" else 9216,
                                    "svh":9216 if role=="w2" else 4608}[field]
                        assert len(data) == expected
                        fields.append(dict(key=key,start=bank.tell(),bytes=len(data),sha256=sha(data)))
                        bank.write(data)
                        digest.update(data)
        summaries[name] = dict(expert_ids=ids,bits=bits,bytes=(out/name).stat().st_size,
                               sha256=digest.hexdigest(),fields=fields)
    activation = native.read_text()
    assert sha(native.read_bytes()) == "419e3a1745bc6216566deac70509259e1c5fdd58448de7725b86dbfca7f3d1a1"
    anchor = "template <bool Mapped = false>\n__global__ void ink2g_swiglu_kernel("
    assert activation.count(anchor) == 1
    start = activation.index(anchor)
    end = activation.index("\n}\n",start)+3
    activation = activation[start:end]
    (out/"native_swiglu.cuh").write_text(activation)
    report = dict(checkpoint=record["revision"],fields_manifest_sha256=sha(manifest.read_bytes()),banks=summaries,
                  activation_parent_sha256=sha(native.read_bytes()),activation_sha256=sha(activation.encode()))
    (out/"operator-fixtures.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    prepare(*(Path(x) for x in sys.argv[1:]))
