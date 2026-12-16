"""Exercise the four-arm parser using transformed historical controls, never timed evidence."""
import copy
import json
from pathlib import Path
import tempfile

import ada_stack as stack
from ada_verify_graph import PATTERN, inputs, plan, read, require


LANE = Path(__file__).resolve().parents[1]
BASE = LANE / "ada-1216"
ROOT = BASE / "verify-graph"
PROGRAM = "a05940c01ea36bcd12ee22a45f32a769fb422085038a9d7f8214bf73e3ef2b63"


def simulated(stats, mode, multi, rounds):
    active = mode in ("graph", "stack")
    fused = mode in ("fusions", "stack")
    graphs = copy.deepcopy(stats) if active else None
    extra = 0
    if active:
        graphs["fused"] = fused
        for w in graphs["widths"]:
            count = w["chunks"]
            w["fused_layers"] = 29 if fused and count > 1 else 0
            if fused and count > 1:
                w["device_copies"] = 0 if multi else (w["width"]-1) * 29
                extra += (count - 2) * 29
    banks = None
    if fused:
        banks = {"conv_total": rounds*30, "glu_total": rounds*40, "conv_host": rounds*30-extra,
                 "glu_host": rounds*40-extra,"replayed_layers": extra}
    return graphs, banks


def rejected(check):
    try:
        check()
    except (AssertionError, ValueError):
        return
    raise AssertionError("corruption escaped")


def sample(data, arm, rep):
    trace = {}
    warm = {}
    for process in (0, 1):
        cfg, *rows = read(ROOT / f"{process}-{arm}.jsonl")
        for request, row in zip(plan(data, process), rows, strict=True):
            key = (row["kind"], row["name"])
            if request["verify_graph"]:
                trace[key] = row
            else:
                warm[key] = row
    require(trace.keys() == warm.keys(), "historical pairs")
    requests = list(stack.schedule(data, rep))
    generated = [cfg]
    for req in requests:
        key = (req["kind"], req["name"])
        mode = stack.NAMES[req["verify_graph"] + 2 * req["verify_fusions"]]
        row = copy.deepcopy((trace if req["verify_graph"] else warm)[key])
        stats = row["spec"]
        stats["verify_graph"], stats["verify_fusions"] = simulated(
            stats["verify_graph"], mode, True, stats["rounds"] - stats["zero_draft_rounds"])
        generated.append(row)
    return generated, requests


def gate_fixtures(folder):
    for source, target in (("verify-conv/kernel.log", "conv.log"), ("verify-glu/kernel.log","glu.log"),
                           ("verify-graph/parity.log","parity.log"), ("verify-graph/replay/pattern.csv",
                                                                     "replay/pattern.csv")):
        (folder / target).write_bytes((BASE / source).read_bytes())
    for mt in (1,0):
        for mode in stack.NAMES:
            old = "graph" if mode in ("graph","stack") else "eager"
            label = f"{mode}-mt{mt}"
            for stem in ("hidden-gate","rewind-bit-replay"):
                src = ROOT / "replay" / f"{stem}-{old}-mt{mt}.tsv"
                text = src.read_text().replace(PROGRAM,stack.GATE).replace(f"label={old}-mt{mt}",f"label={label}")
                if stem == "rewind-bit-replay":
                    lines = text.splitlines()
                    graph = [json.loads(x.split("=",1)[1]) for x in lines if x.startswith("# verify_graph=")]
                    graph,banks = simulated(graph[0] if graph else None,mode,mt,len(PATTERN))
                    content = [v for v in lines[:-1] if not v.startswith("# verify_graph=")]
                    if graph:
                        content.append("# verify_graph=" + json.dumps(graph))
                    if banks:
                        content.append("# verify_fusions=" + json.dumps(banks))
                    text = "\n".join([*content,lines[-1]])+"\n"
                (folder / "replay" / f"{stem}-{label}.tsv").write_text(text)
            with (folder/"replay"/f"probe-logits-{label}.bin").open("xb") as f:
                f.truncate(10*248320*4)
    require(len(stack.gates(folder)) == 8, "gate count")
    bad = folder/"replay"/"rewind-bit-replay-stack-mt1.tsv"
    original = bad.read_text()
    for a,b in (("0\t2\t1\t0\ttrue","0\t2\t1\t0\tfalse"), ('"device_copies": 0','"device_copies": 3'),
                ('"fused_layers": 29','"fused_layers": 28'), ('"conv_total": 1830','"conv_total": 1831'),
                (stack.GATE,"bad")):
        assert a in original
        bad.write_text(original.replace(a,b))
        rejected(lambda:stack.gates(folder))
    bad.write_text(original)
    with (folder/"replay"/"probe-logits-stack-mt0.bin").open("r+b") as f:
        f.write(b"\x01")
    rejected(lambda:stack.gates(folder))


def controls():
    files = {
        "warmed/speed.jsonl": "speed.jsonl",
        "cross-1/plain.jsonl": "ada-cross/plain.jsonl",
        "cross-1/inputs.jsonl": "ada-cross/inputs.jsonl",
        "inspect-3/inspect.jsonl": "ada-inspect/inspect.jsonl",
        "results-1/published/speed/speed-k0.jsonl": "ada-integrated/published/speed/speed-k0.jsonl",
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dest, src in files.items():
            f = root / dest
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes((LANE / "tether" / src).read_bytes())
        return inputs(root)


def main():
    data = controls()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder/"replay").mkdir()
        gate_fixtures(folder)
    for arm in ("tether","mtp"):
        for rep in range(5):
            rows, requests = sample(data, arm, rep)
            require(len(stack.parse(rows,requests,data,arm)) == 8, "groups")
        def check(rows=rows, requests=requests, arm=arm):
            stack.parse(rows,requests,data,arm)
        row = next(r for r in rows[25:] if r["spec"]["verify_graph"] and r["spec"]["verify_fusions"])
        spec = row["spec"]
        largest = max(spec["verify_graph"]["widths"],key=lambda w:w["chunks"])
        for item,key in ((rows[0],"mtp_loaded"),(rows[0],"draft_width"),(spec,"drafted"),(spec,"accepted"),
                         (spec,"cutoff"),(largest,"captures"),(largest,"launches"),(largest,"device_copies"),
                         (spec["verify_fusions"],"replayed_layers"),(spec["verify_fusions"],"glu_host"),
                         (spec["verify_fusions"],"conv_total"),(row["tokens"],0)):
            prev = item[key]
            item[key] = prev+1
            rejected(check)
            item[key] = prev
        check()
    print("CONTRACT ONLY: 8 replay fixtures, 1,440 scheduled rows and 30 corruptions rejected.")


if __name__ == "__main__":
    main()
