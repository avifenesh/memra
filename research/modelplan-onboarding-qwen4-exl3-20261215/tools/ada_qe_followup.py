"""QEngine: separate bounded responses, screen logits and the deployed head."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import ada_bench
from ada_qengine import debug_logits, generate, rows, start


def check(value, why):
    if not value:
        raise ValueError(why)


def write(out, data):
    print(json.dumps(data, allow_nan=False), file=out, flush=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def debug_row(engine, ids, constrained=False):
    slot, token, _, _ = start(engine, ids, 0, 1, constrained)
    try:
        x = debug_logits(engine)
        before = engine.logits_row(slot, 0) if constrained else None
        return token, x, before
    finally:
        engine.release(slot)


def explain(engine, out, int8):
    """At K0 test the two different API surfaces on the original first three inputs."""
    with (out / "head-check.jsonl").open("x") as report:
        for i, ids in enumerate(list(rows(Path("inputs/choice.ids")))[:3]):
            token, x, before = debug_row(engine, ids, True)
            plain, final, _ = debug_row(engine, ids)
            check(before is not None and np.isfinite(before).all(), "missing constrained logits")
            changed = int(np.count_nonzero(x != before))
            changes = int(np.count_nonzero(final != before))
            write(report, dict(index=i, token=token, plain=plain,
                captured_top=int(before.argmax()), constrained_debug_top=int(x.argmax()),
                plain_debug_top=int(final.argmax()), changed=changed, plain_changed=changes,
                captured_sha256=ada_bench.sha(before.tobytes()), debug_sha256=ada_bench.sha(x.tobytes()),
                plain_sha256=ada_bench.sha(final.tobytes()), screen_rank=1+int((before > before[token]).sum())))
            check(x[token] == x.max() and final[plain] == final.max(), "post-scatter argmax")
            check((changed == changes == 0) if int8 else (0 < changed <= 64 and 0 < changes <= 16),
                  "unexpected rescore extent")


def score_panel(engine, out, name):
    root = Path("inputs")
    src = root / (name + ".ids")
    target = out / (name + ".f32")
    count = {"choice": 120, "panel": 288}[name]
    observed = []
    with target.open("xb") as blob, (out / (name + ".audit.jsonl")).open("x") as audit:
        for i, ids in enumerate(rows(src)):
            token, x, _ = debug_row(engine, ids)
            raw = x.astype("<f4", copy=False).tobytes()
            top = int(x.argmax())
            write(audit, dict(index=i, length=len(ids), ids_sha256=ada_bench.sha(np.array(ids, "<i4").tobytes()),
                              row_sha256=ada_bench.sha(raw), token=token, top=top, max=float(x.max()),
                              token_logit=float(x[token]), equality=bool(x[token] == x.max())))
            observed.append(token)
            blob.write(raw)
    check(len(observed) == count and target.stat().st_size == count*248320*4, "row coverage")
    # Bind the actual prefixes read by the engine to the scorer's inputs.
    audit = list(map(json.loads, (out / (name + ".audit.jsonl")).read_text().splitlines()))
    if name == "choice":
        prefixes = [r["ids"] for r in json.loads((root/"cases.json").read_bytes())
                    if r["name"].startswith(("nemo-gmmlu_he:", "nemo-mmlu_prox:"))]
    else:
        with np.load(root/"panel.npz", allow_pickle=False) as data:
            v, offsets = data["tokens"], data["offsets"]
            prefixes = [v[a:b] for a,b in zip(offsets, offsets[1:])]
    check(all(rec["ids_sha256"] == ada_bench.sha(np.asarray(ids, "<i4").tobytes())
              for rec, ids in zip(audit, prefixes, strict=True)), "wrong scoring prefixes")
    args = argparse.Namespace(inputs=root, choice_dump=target, dump=target)
    samples = []
    (ada_bench.choices if name == "choice" else ada_bench.panel)(args, None, samples.append)
    check(len(samples) == count, "missing scores")
    bad = [r["index"] for r in audit if not r["equality"]]
    with (out / (name + ".jsonl")).open("x") as f:
        write(f, dict(kind="config", inputs=digest(src), dump_sha256=digest(target),
                      api="qe_debug_logits", unconstrained=True, argmax_disagreements=bad))
        for sample in samples:
            write(f, sample)
        write(f, dict(kind="complete"))
    target.unlink()
    check(not bad, f"{name}: mixed logit argmax disagrees with generated choice at {bad}")


def generate_suite(engine, out, suite, depth, cfg):
    src = {"speed": "warmed/speed.jsonl", "math": "math1024/math.jsonl",
           "short-retrieval": "inputs/short-retrieval.jsonl",
           "history": "integrated-v1/cross-1/inputs.jsonl"}[suite]
    cases = list(map(json.loads, Path(src).read_text().splitlines()))
    with (out / f"{suite}-k{depth}.jsonl").open("x") as f:
        write(f, dict(cfg, inputs=digest(Path(src)), depth=depth))
        for case in cases:
            row = generate(engine, case, depth)
            check(row["processed"] <= case["limit"] and
                  (row["stop"] is not None or row["processed"] == case["limit"]), "reply length")
            if case["name"] == "stop":
                check(row["stop"] == 1 and row["tokens"] == [22], "stop gate")
            write(f, row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=("plain", "int8", "adaptive", "fixed", "mtp", "block"))
    a = p.parse_args()
    sys.path.insert(0, str(a.repo/"server"))
    from engine import Engine
    out = a.out / a.arm
    out.mkdir()
    lib = a.repo / "build-89/libqflash_q35.so"
    head8 = a.arm == "int8"
    block = a.arm in ("fixed", "adaptive", "block")
    depth = 0 if a.arm in ("plain", "int8") else 2
    check(os.environ["FLASH_DFLASH"] == str(int(block)) and
          os.environ["FLASH_HEAD4R"] == ("0" if head8 else "16"), "wrong environment")
    cfg = dict(kind="config", binary=digest(lib), limit_after_prefill=True, arm=a.arm, start_ns=time.time_ns(),
               settings={k:v for k,v in os.environ.items() if k.startswith("FLASH_")},
               tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"))
    t = time.perf_counter()
    engine = Engine(str(a.model), devices="0", max_t=16384, lib_path=str(lib))
    try:
        engine.lib.qe_draft_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
        engine.lib.qe_draft_stats.restype = None
        check(engine.vocab() == 248320 and engine.max_t == 16384 and len(engine.slots) == 1 and
              not engine.kv_in_ram and engine.caps["chunked"] and
              {"qe_reset", "qe_set_limit", "qe_set_no_lookup"} <= engine.fns, "engine capabilities")
        cfg.update(load_s=time.perf_counter()-t, context=engine.max_t, kv_in_ram=engine.kv_in_ram)
        with (out/"config.json").open("x") as f:
            write(f, cfg)
        # First measure full-budget work. Each new suite also begins with its own warmups.
        suites = {"plain": ["history"], "int8": ["speed", "math"],
                  "adaptive": ["speed", "history", "math", "short-retrieval"],
                  "block": ["speed", "history"], "fixed": ["speed"],
                  "mtp": ["speed", "history", "math"]}[a.arm]
        failed = []
        operations = {name: (lambda name=name: generate_suite(engine, out, name, depth, cfg)) for name in suites}
        if not depth:
            operations.update({"head-check": lambda: explain(engine, out, head8),
                               "choice": lambda: score_panel(engine, out, "choice"),
                               "panel": lambda: score_panel(engine, out, "panel")})
        with (out/"stages.jsonl").open("x") as stages:
            for name, fn in operations.items():
                start_ns = time.time_ns()
                try:
                    fn()
                except ValueError as exc:
                    failed.append(name)
                    write(stages, dict(stage=name, error=str(exc), start_ns=start_ns, end_ns=time.time_ns()))
                    continue
                write(stages, dict(stage=name, start_ns=start_ns, end_ns=time.time_ns(), ok=True))
        check(not failed, f"failed stages: {failed}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
