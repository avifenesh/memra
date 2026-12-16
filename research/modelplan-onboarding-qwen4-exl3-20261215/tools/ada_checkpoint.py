"""Full-vocabulary diagnostic for the Qwen4-MoE pack probe, not a support gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


TOKENS = [1, 2, 3, 4]
VOCAB = 248320


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(ck, out):
    from ada_bench import Exl
    engine = Exl(argparse.Namespace(model=ck, ram=False, draft=0, context=4096,
                                    chunk=1024, kv=16, sparse=0))
    if engine.meta["version"] != "1.7.4":
        raise ValueError(engine.meta)
    values = engine.request(dict(ids=TOKENS, name="pack-probe", limit=1), logits=True)
    if values.shape != (VOCAB,) or not np.isfinite(values).all():
        raise ValueError("masked or incomplete output")
    with (out/"oracle.f32").open("xb") as f:
        f.write(values.astype("<f4").tobytes())
    (out/"oracle.json").write_text(json.dumps(engine.meta, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--manifest")
    p.add_argument("--reference", action="store_true")
    a = p.parse_args()
    if a.reference:
        return reference(a.model, a.out)
    manifest = a.model/"MANIFEST.sha256"
    if not a.gate or digest(manifest) != a.manifest:
        p.error("need native gate and pinned manifest hash")
    a.out.mkdir()
    files = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name in files or name != Path(name).name or digest(a.model/name) != sha:
            raise ValueError(name)
        files[name] = sha
    if {p.name for p in a.model.glob("*.safetensors")} != {n for n in files if n.endswith(".safetensors")}:
        raise ValueError("unexpected tensor inventory")
    ids = a.out/"probe.ids"
    ids.write_bytes(struct.pack("<6I", 1, len(TOKENS), *TOKENS))
    with (a.out/"oracle.log").open("x") as log:
        subprocess.run([sys.executable, __file__, a.model, a.out, "--reference"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    ref = np.fromfile(a.out/"oracle.f32", "<f4").astype(np.float64)
    receipt = dict(tokens=TOKENS, vocab=VOCAB, manifest=a.manifest, entries=len(files),
                   runner=digest(a.gate), oracle=digest(a.out/"oracle.f32"),
                   capture=digest(Path(__file__)), generator=digest(Path(__file__).with_name("ada_bench.py")),
                   reference_argmax=int(ref.argmax()), oracle_meta=json.loads((a.out/"oracle.json").read_text()),
                   native={}, qualification="diagnostic only: different numeric programs")
    for label, seams, extra in [
            ("f32", "kvq=0,idxq=f32,trunkw8=0,graph=0", []),
            ("bf16", "kvq,idxq=q8,trunkw8=0,graph=0", ["--exl3-trunk-bf16"])]:
        raw = a.out/(label+".f32")
        env = dict(os.environ, MEMRA_Q4E_SEAMS=seams, MEMRA_Q4E_PREFILL_CHUNK="128")
        with (a.out/(label+".log")).open("x") as log:
            subprocess.run([a.gate.resolve(), a.model, a.out/label, "--label", label,
                            "--ngram-mapped", "--diet-at-load", *extra, "--panel", ids, raw],
                           stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
        x = np.fromfile(raw, "<f4").astype(np.float64)
        if x.shape != (VOCAB,) or not np.isfinite(x).all():
            raise ValueError("invalid native logits")
        diff = np.abs(x-ref)
        lp, lq = [v-np.logaddexp.reduce(v) for v in (ref,x)]
        receipt["native"][label] = dict(seams=seams, sha256=digest(raw), argmax=int(x.argmax()),
            kl_nats=float(np.exp(lp) @ (lp-lq)), max_abs=float(diff.max()), worst=int(diff.argmax()),
            rms=float(np.sqrt(np.mean(diff**2))), outside_f32_band=int((diff > 1e-5+1e-5*np.abs(ref)).sum()))
    text = json.dumps(receipt, indent=2, allow_nan=False)
    (a.out/"comparison.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
