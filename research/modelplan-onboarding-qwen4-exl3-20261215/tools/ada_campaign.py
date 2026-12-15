"""Serialized, fresh-process comparisons. Caller holds the machine's GPU lease."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return list(map(json.loads, path.read_text().splitlines()))


def summarize(path, native):
    rows = load(path)
    # Native decoded files contain only requests; the original JSONL owns
    # device residency and launch settings. Keep the first warmup intact.
    cfg = load(path.with_name(path.name.removesuffix(".decoded.jsonl") + ".jsonl"))[0] if native else rows.pop(0)
    if cfg["kind"] != "config":
        raise ValueError(f"missing configuration: {path}")
    if not native and rows.pop() != {"kind": "complete"}:
        raise RuntimeError(f"incomplete: {path}")
    result = {}
    for r in rows:
        if r["kind"] != "speed":
            continue
        if r.get("cached") or r.get("length_match") is False:
            raise ValueError(f"cached or unmatched input: {r['name']}")
        n = r["processed" if native else "n"]
        if n != 192 or (native and r["stop"] is not None):
            continue
        decode = r["decode_s"]
        result[r["name"]] = dict(wall=n/r["wall_s"], decode=(n-1)/decode,
                                 ttft_ms=r["ttft_s"]*1000, sha=r["input_sha256"])
    print(path.name, len(result), "full sequences", flush=True)
    if not result:
        return
    print({k: round(statistics.geometric_mean(v[k] for v in result.values()), 3)
           for k in ("wall", "decode", "ttft_ms")}, flush=True)
    if native and "total_bytes" in cfg:
        print("device used at load / max observed after request (GiB)",
              *[round((cfg["total_bytes"]-b)/2**30, 3) for b in
                (cfg["free_bytes"], min(r["free_bytes"] for r in rows))], flush=True)
    path.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2))


def run(a, label, kind, depth, graph=False):
    native = a.engine in ("memra", "ninfer")
    prefix = a.out / label
    raw = prefix.with_suffix(".jsonl")
    script = Path(__file__).parent
    env = dict(os.environ)
    inp = a.inputs / f"{kind}.jsonl"
    if native:
        if a.engine == "memra":
            env.update(MEMRA_Q4E_EXL3_TRUNK=a.trunk, MEMRA_Q4E_SEAMS=a.seams + f",graph={int(graph)}")
        cmd = [str(a.bin.resolve()), str(a.ckpt), str(depth), str(a.context if a.engine=="ninfer" else a.chunk)]
        if a.engine == "memra" and depth and getattr(a, "draft_ids", None):
            cmd.append(str(a.draft_ids))
        if a.engine == "memra" and depth and getattr(a, "dflash2", None):
            cmd.extend(["--dflash2",str(a.dflash2)])
        if a.engine == "memra" and depth and getattr(a, "tether", None):
            cmd.extend(["--tether", str(a.tether)])
    else:
        cmd = [sys.executable, str(script/"ada_bench.py"), str(raw), "--model", str(a.ckpt),
               "--inputs", str(a.inputs), "--tasks", "long" if kind=="retrieval" else kind,
               "--draft", str(depth), "--context", str(a.context), "--chunk", str(a.chunk),
               "--kv", str(a.kv)]
    with prefix.with_suffix(".meta.json").open("x") as f:
        json.dump(dict(args=vars(a), command=cmd, binary=digest(Path(cmd[0])),
                       draft_ids=digest(a.draft_ids) if depth and getattr(a, "draft_ids", None) else None,
                       manifest=digest(a.ckpt/"MANIFEST.sha256") if (a.ckpt/"MANIFEST.sha256").exists() else None,
                       inputs=digest(inp if native else a.inputs/"cases.json"),
                       settings={"NVIDIA_TF32_OVERRIDE": env.get("NVIDIA_TF32_OVERRIDE"),
                                 **{k:v for k,v in env.items()
                                    if k.startswith("MEMRA_Q4E_") or k=="MEMRA_DFLASH_PREC"}}),
                  f, default=str, indent=2)
    print(label, flush=True)
    with prefix.with_suffix(".log").open("x") as log, prefix.with_suffix(".gpu.csv").open("x") as gpu:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,name,memory.used,memory.free,"
                                    "temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu",
                                    "--format=csv", "-lms", "250"], stdout=gpu, stderr=log)
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            if native:
                with inp.open() as stdin, raw.open("x") as out:
                    subprocess.run(cmd, env=env, stdin=stdin, stdout=out, stderr=log, check=True)
            else:
                subprocess.run(cmd, env=env, stdout=log, stderr=log, check=True)
        except subprocess.CalledProcessError:
            subprocess.run(["nvidia-smi"], stdout=log, stderr=log)
            raise
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            prefix.with_suffix(".io.json").write_text(json.dumps({
                k:getattr(after,k)-getattr(before,k)
                for k in ("ru_majflt","ru_minflt","ru_inblock","ru_oublock","ru_utime","ru_stime")
            }))
            monitor.terminate()
            monitor.wait()
    if native:
        tokenizer = getattr(a, "tokenizer", None) or a.ckpt/"tokenizer.json"
        subprocess.run([sys.executable, str(script/"ada_native.py"), "--tokenizer", str(tokenizer),
                        "--inputs", str(a.inputs), "--suite", kind, str(raw)], check=True)
    if kind == "speed":
        summarize(raw.with_suffix(".decoded.jsonl") if native else raw, native)
    return raw


def arithmetic(path, cfg):
    # Old binaries do not identify their program. Never infer an unset
    # override from a missing field in an old receipt.
    flags = set()
    if "tf32_override" in cfg:
        flags.add(cfg["tf32_override"])
    meta = Path(path).with_suffix(".meta.json")
    if meta.exists():
        settings = json.loads(meta.read_text()).get("settings", {})
        if "NVIDIA_TF32_OVERRIDE" in settings:
            flags.add(settings["NVIDIA_TF32_OVERRIDE"])
    if len(flags) > 1:
        raise ValueError(f"{path}: inconsistent NVIDIA_TF32_OVERRIDE in binary and campaign")
    return flags


def compare(base, other):
    cfg_a, *a = load(base)
    cfg_b, *b = load(other)
    if len(arithmetic(base, cfg_a) | arithmetic(other, cfg_b)) > 1:
        raise ValueError(f"{other}: NVIDIA_TF32_OVERRIDE differs from {base}")
    if not a or len(a) != len(b):
        raise ValueError("unmatched suite")
    for x,y in zip(a,b):
        if any(x[k]!=y[k] for k in ("name","tokens","stop","prompt","processed")):
            pos = next((i for i,(u,v) in enumerate(zip(x["tokens"],y["tokens"])) if u!=v),
                       min(len(x["tokens"]),len(y["tokens"])))
            raise ValueError(f"{other}: {x['name']} differs at token {pos}")
    print(f"{other}: {len(a)} identical continuations and stops", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["memra", "exl", "ninfer"])
    p.add_argument("ckpt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bin", type=Path, default=Path("qwen4exp_ids"))
    p.add_argument("--tokenizer", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--draft-ids", type=Path, help="Memra draft shortlist; EXL3 requires aligned 128-row blocks")
    mode.add_argument("--dflash2", type=Path, help="Causal DFlash2 export instead of MTP")
    mode.add_argument("--tether", type=Path, help="Qwen4 Tether v4 export instead of MTP")
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--trunk", choices=["bf16", "f32"], default="bf16")
    p.add_argument("--seams", default="kvq,idxq=q8,trunkw8=0")
    p.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--graph", action="store_true")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--kv", type=int, choices=[8,16], default=16)
    p.add_argument("--suite", default="speed", choices=["test", "speed", "extended", "retrieval", "math", "short-retrieval"])
    a = p.parse_args()
    if a.draft_ids and (a.engine != "memra" or not any(a.depths)):
        p.error("--draft-ids requires Memra with a positive draft depth")
    limit = 8 if a.tether else 7
    if (a.dflash2 or a.tether) and (a.engine != "memra" or not any(a.depths) or not all(0<=d<=limit for d in a.depths)):
        p.error(f"block drafting requires Memra and at least one depth in 1..{limit}")
    if a.engine=="exl" and (a.suite in ("test", "short-retrieval") or a.graph):
        p.error("test, short-retrieval and graph are native-only")
    if a.engine=="ninfer" and (not a.tokenizer or a.graph):
        p.error("ninfer requires --tokenizer and controls its own graph settings")
    a.out.mkdir(parents=True, exist_ok=True)
    ref = None
    for d in a.depths:
        path = run(a, f"{a.suite}-k{d}", a.suite, d)
        if a.engine == "memra":
            if d == 0:
                ref = path
                if a.graph:
                    compare(ref, run(a, f"{a.suite}-graph", a.suite, 0, True))
            elif ref:
                compare(ref, path)


if __name__ == "__main__":
    main()
