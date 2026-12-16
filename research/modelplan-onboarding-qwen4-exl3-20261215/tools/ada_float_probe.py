"""Measure the cache and trunk changes separately on fixed scoring prefixes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import numpy as np

import ada_bench


V = 248320
CHECK = [0, 1, 2, 3, 4, 5, 6, 7, 192, 193, 193, 0]
SEAMS = "kvq=0,idxq=f32,trunkw8=0,graph=0"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(rows):
    return struct.pack("<I", len(rows)) + b"".join(
        struct.pack("<I", len(ids)) + np.asarray(ids, "<u4").tobytes() for ids in rows)


def prefixes(root):
    src = root/"inputs"
    choices = [c["ids"] for c in json.loads((src/"cases.json").read_bytes())
               if c["name"].startswith(("nemo-gmmlu_he:", "nemo-mmlu_prox:"))]
    with np.load(src/"panel.npz", allow_pickle=False) as data:
        ids, off = data["tokens"], data["offsets"]
        panel = [ids[i:j].tolist() for i, j in zip(off, off[1:])]
        check(int(data["vocab"]) == V and len(panel) == 288 and len(choices) == 120, "panels")
    controls = [panel[i] for i in CHECK]
    check(pack(panel) == (src/"panel.ids").read_bytes() and
          pack(choices) == (src/"choice.ids").read_bytes() and
          pack(controls) == (root/"panel-check.ids").read_bytes(), "source prefix mismatch")
    # Reverse by length, so each sentinel forces a fresh state within the
    # same process. None is extended. Each must match its live panel row.
    order = sorted(CHECK, key=lambda i: -len(panel[i]))
    all_rows = [[1, 2, 3, 4]] + choices + panel + [panel[i] for i in order]
    used = [i for i, (a, b) in enumerate(zip(all_rows, all_rows[1:]), 1)
            if not len(a) % 128 and len(a) < len(b) and b[:len(a)] == a]
    check(used == [121+i for i in range(288) if i % 8] and
          sum(len(all_rows[i-1]) for i in used) == 741888, "prefix reuse")
    return all_rows, order


def diff(a, b):
    x, y = a.astype(np.float64), b.astype(np.float64)
    d = y-x
    logp, logq = [v-v.max()-np.log(np.exp(v-v.max()).sum()) for v in (x, y)]
    return dict(kl=float(np.sum(np.exp(logp)*(logp-logq))), max_abs=float(np.abs(d).max()),
                rms=float(np.sqrt(np.mean(d*d))), rms_centered=float(np.std(d)),
                outside_f32=int(np.sum(np.abs(d) > 1e-5+1e-5*np.abs(x))),
                a_top=int(x.argmax()), b_top=int(y.argmax()))


def write(f, row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)


def logit_capture(root, dest, gate, ckpt, label, archival, raw_ref=None):
    dest.mkdir()
    seqs, order = prefixes(root)
    source = dest/"inputs.bin"
    with source.open("xb") as f:
        f.write(pack(seqs))
    raw = dest/"scores.f32"
    command = [gate.resolve(), ckpt, dest/"loader", "--label", label, "--diet-at-load", "--ngram-mapped"]
    if label == "bf16":
        command.append("--exl3-trunk-bf16")
    command.extend(["--panel-extend", source, raw])
    env = dict(os.environ, MEMRA_Q4E_PREFILL_CHUNK="128", MEMRA_Q4E_SEAMS=SEAMS)
    check("NVIDIA_TF32_OVERRIDE" not in env and "MEMRA_Q4E_EXL3_TRUNK" not in env, "arithmetic")
    meta = dict(kind="config", trunk=label, seams=SEAMS, chunk=128, vocabulary=V,
                binary=sha(gate), manifest=sha(ckpt/"MANIFEST.sha256"), start_ns=time.time_ns(),
                combined_input_sha256=sha(source), archival_sha256=sha(archival),
                command=list(map(str, command)), tf32_override=None)
    with (dest/"launch.json").open("x") as f:
        write(f, meta)
    log = dest/"loader.log"
    with log.open("x") as f:
        subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    meta.update(end_ns=time.time_ns(), dump_sha256=sha(raw))
    check(re.search(r"panel-done\s+n=421\s+chunk=128\s+reused=741888\b", log.read_text()), "loader")
    check(raw.stat().st_size == len(seqs)*V*4, "incomplete dump")
    scores = np.memmap(raw, dtype="<f4", mode="r").reshape(len(seqs), V)
    check(all(np.isfinite(x).all() for x in scores), "masked logits")
    check(all(scores[121+i].tobytes() == row.tobytes() for i,row in zip(order, scores[409:], strict=True)),
          "fresh and extended rows differ")
    meta.update(fresh_indices=order, reused_tokens=741888)
    q8 = np.fromfile(archival, dtype="<f4").reshape(len(CHECK), V)
    check(np.isfinite(q8).all(), "archival logits")
    with (dest/"cache-check.jsonl").open("x") as f:
        for i,x in zip(CHECK, q8, strict=True):
            write(f, dict(panel_index=i, **diff(x, scores[121+i])))
    if raw_ref is not None:
        ref = np.memmap(raw_ref, dtype="<f4", mode="r").reshape(len(seqs), V)
        meta["bf16_float_sha256"] = sha(raw_ref)
        with (dest/"bf16-to-f32.jsonl").open("x") as f:
            for i, (x,y) in enumerate(zip(ref[:409],scores[:409],strict=True)):
                write(f, dict(index=i, **diff(x, y)))
    with (dest/"audit.jsonl").open("x") as f:
        for i,(ids,x) in enumerate(zip(seqs,scores,strict=True)):
            write(f, dict(index=i,length=len(ids),ids_sha256=ada_bench.sha(np.asarray(ids,"<u4").tobytes()),
                          sha256=ada_bench.sha(x.tobytes()), top=int(x.argmax()), maximum=float(x.max())))

    class Reader:
        def __init__(self, start):
            self.index = start

        def request(self, case, logits):
            check(logits and case["ids"] == seqs[self.index], f"prefix {self.index}")
            self.index += 1
            return scores[self.index-1]

    args = argparse.Namespace(inputs=root/"inputs", choice_dump=None, dump=None)
    for name, fn, start, count in (("choice", ada_bench.choices, 1, 120), ("panel", ada_bench.panel, 121, 288)):
        records = []
        fn(args, Reader(start), records.append)
        check(len(records) == count and all(r["kind"] == name for r in records), name)
        with (dest/f"{name}.jsonl").open("x") as f:
            write(f, meta)
            for row in records:
                write(f, row)
            write(f, dict(kind="complete"))
    with (dest/"control.f32").open("xb") as f:
        f.write(scores[0].tobytes())
    print(dest, len(seqs), "rows; all fresh sentinels identical; SHA", meta["dump_sha256"], flush=True)
    source.unlink()
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "out", "gate", "target", "archival"):
        p.add_argument(name, type=Path)
    p.add_argument("--trunk", choices=("f32","bf16"), required=True)
    p.add_argument("--bf16-ref", type=Path)
    a = p.parse_args()
    logit_capture(a.root, a.out, a.gate, a.target, a.trunk, a.archival, a.bf16_ref)
