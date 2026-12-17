"""Locate cross-program drift without changing the ExLlamaV3 residual schedule."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ada_checkpoint import TOKENS, VOCAB, digest

FIRST = {"entry": 2048, "attn_mix": 2048, "attn_out": 2048,
         "attn_wide": 8192, "mlp_mix": 2048, "mlp_out": 2048}


def capture(model, out, reference):
    from ada_bench import Exl
    from exllamav3.modules.hyperconnections import hc_flush

    engine = Exl(argparse.Namespace(model=model, ram=False, draft=0, context=4096,
                                    chunk=1024, kv=16, sparse=0))
    if engine.meta["version"] != "1.7.4" or engine.meta["fused"] != 40:
        raise ValueError(engine.meta)
    snapshots = {}
    deferred = {}
    # Patching block.forward forces the generator to flush HC before each
    # block. Instead observe each residual write and finish a private copy.
    def observe(name, apply):
        def record(x, y, post, comb, params):
            if name in ("attn_wide", "layer0"):
                snapshots["attn_out" if name == "attn_wide" else "mlp_out"] = y[0, -1].clone()
            result = apply(x, y, post, comb, params)
            pending = params.get("hc_pending")
            private = result.clone()
            if pending is not None:
                if pending[0].data_ptr() != result.data_ptr():
                    raise ValueError("unexpected pending stream storage")
                hc_flush({"hc_pending": (private, *pending[1:])})
            snapshots[name] = private[0, -1].flatten()
            deferred.setdefault(name, []).append((result.shape[1], pending is not None))
            return result
        return record

    def observe_mix(name, mix):
        def record(streams, params):
            if name == "attn_mix":
                snapshots["entry"] = streams[0, -1, 0].clone()
            result = mix(streams, params)
            snapshots[name] = result[2][0, -1].clone()
            return result
        return record

    model = engine.gen.model
    for m in model.modules:
        if getattr(m, "mlp_hc", None) is not None:
            name = "layer" + m.key.rsplit(".", 1)[1]
            if name == "layer0":
                m.attn_hc.mix = observe_mix("attn_mix", m.attn_hc.mix)
                m.mlp_hc.mix = observe_mix("mlp_mix", m.mlp_hc.mix)
                m.attn_hc.apply_ = observe("attn_wide", m.attn_hc.apply_)
            m.mlp_hc.apply_ = observe(name, m.mlp_hc.apply_)
    head = model.modules[model.logit_layer_idx]
    forward = head.forward

    def sample_head(x, *args, **kwargs):
        snapshots["exit_mixer"] = x[0, -1].clone()
        return forward(x, *args, **kwargs)

    head.forward = sample_head
    values = engine.request(dict(ids=TOKENS, name="pack-probe", limit=1), logits=True)
    if values.astype("<f4").tobytes() != (reference/"oracle.f32").read_bytes():
        raise ValueError("observing states changed the reference logits")
    (out/"input-ids.txt").write_text(" ".join(map(str, TOKENS))+"\n")
    (out/"schedule.json").write_text(json.dumps(deferred, indent=2)+"\n")
    with (out/"manifest.tsv").open("x") as manifest:
        for name, width in [*FIRST.items(), *((f"layer{i}", 8192) for i in range(40)),
                            ("exit_mixer", 2048), ("logits", VOCAB)]:
            row = values if name == "logits" else snapshots[name].float().cpu().numpy()
            if row.shape != (width,) or not np.isfinite(row).all():
                raise ValueError(name)
            row.astype("<f4").tofile(out/f"{name}.f32")
            print(name, 1, width, name+".f32", sep="\t", file=manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "out", "reference", "gate"):
        p.add_argument(arg, type=Path)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--gate-sha256", required=True, help="Pin the instrumented gate independently")
    a = p.parse_args()
    if a.capture:
        return capture(a.model, a.out, a.reference)
    ref = json.loads((a.reference/"comparison.json").read_text())
    if (digest(a.model/"MANIFEST.sha256") != ref["manifest"] or ref["tokens"] != TOKENS
            or digest(a.gate) != a.gate_sha256 or digest(a.reference/"oracle.f32") != ref["oracle"]
            or digest(Path(__file__).with_name("ada_bench.py")) != ref["generator"]):
        raise ValueError("mismatched diagnostic inputs")
    a.out.mkdir()
    (a.out/"program.json").write_text(json.dumps(dict(
        gate=a.gate_sha256, original_gate=ref["runner"], capture=digest(Path(__file__)),
        manifest=ref["manifest"], oracle=ref["oracle"], tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE")
    ), indent=2)+"\n")
    with (a.out/"capture.log").open("x") as log:
        subprocess.run([sys.executable, *sys.argv, "--capture"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    for mode, extra in [("f32", []), ("bf16", ["--exl3-trunk-bf16"])]:
        env = dict(os.environ, MEMRA_Q4E_SEAMS=ref["native"][mode]["seams"], MEMRA_Q4E_PREFILL_CHUNK="128")
        with (a.out/f"{mode}.log").open("x") as log:
            subprocess.run([a.gate.resolve(), a.model, a.out/mode, "--label", mode,
                            "--ngram-mapped", "--diet-at-load", *extra, "--goldens", a.out],
                           stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
        raw = np.fromfile(a.out/mode/f"probe-logits-{mode}.bin", "<f4").reshape(len(TOKENS), VOCAB)
        prior = a.reference/f"{mode}.f32"
        if not np.isfinite(raw).all() or digest(prior) != ref["native"][mode]["sha256"]:
            raise ValueError(mode)
        if raw[-1].tobytes() != prior.read_bytes():
            raise ValueError(f"{mode}: instrumentation or numerical program changed logits")
        rows = (a.out/mode/f"hidden-gate-{mode}.tsv").read_text().splitlines()
        entries = [s for s in rows if s.split("\t")[0] in
                   [*FIRST, *(f"layer{i}" for i in range(40)), "exit_mixer", "logits"]]
        if len(entries) != 42 + len(FIRST) or not all(np.isfinite(list(map(float, s.split("\t")[1:]))).all() for s in entries):
            raise ValueError("incomplete or nonfinite layer capture")
        (a.out/f"{mode}.tsv").write_text("record\trows\tcols\tmax_abs\tmax_rel\tmean_abs\tref_absmax\n"
                                         + "\n".join(entries)+"\n")
        print(mode, *entries[:len(FIRST)+1], *entries[-2:], sep="\n")


if __name__ == "__main__":
    main()
