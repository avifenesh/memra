"""Four-way probe of the two verifier fusions and target CUDA graph, with offline replay."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import time

from ada_graph_admission import counters, elapsed, inputs, read, require, same_path
from ada_ple_report import samples
from ada_verify_graph import PATTERN, SEGMENTS, close, compare, digest, measure


NAMES = ("eager", "graph", "fusions", "stack")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SEAMS = "kvq,idxq=q8,trunkw8=0,graph=0"
GATE = "4fa0d11e8c42189e006b0035681a21e8eafb90e94d839358db418a7d87a94837"
IDS = "73b592271b8799e63107b0772018a16b73425393836dc3668eac998f46d3e157"


def width_stats(stats, multi, fused, expected, depth):
    require(stats["segments"] == SEGMENTS and stats["gdnmt"] is multi and stats["fused"] is fused,
            "wrong segments, scan or fusions")
    counts = Counter()
    extra = 0
    for w in stats["widths"]:
        t, n = w["width"], w["chunks"]
        require(type(t) is type(n) is int and 2 <= t <= depth + 1 and n > 0 and t not in counts, "width")
        counts[t] = n
        active = n > 1
        require(w["captures"] == len(SEGMENTS) * active and w["launches"] == len(SEGMENTS) * (n - 1),
                "missing capture or launch")
        # GDN mt writes its own prefix snapshots. The fused convolution writes
        # the two saved inputs and the history; no memcpy is needed in this case.
        copied = (0 if fused else (5 if t == 2 else 3)) + (0 if multi else t - 1)
        require(w["device_copies"] == 29 * copied * active and w["fused_layers"] == 29 * fused * active,
                "wrong rewind copy or direct kernel count")
        require((w["kernels"] >= 29 * 11 and w["build_us"] > 0) if active else
                w["kernels"] == w["build_us"] == 0, "unmeasured graph")
        extra += max(0, n - 2) * w["fused_layers"]
    if expected is not None:
        require(counts == Counter(expected), "actual width mismatch")
    return counts, extra


def check_work(mode, mt, graph, fusions, rounds, drafted, depth, widths, timed):
    fused = mode in ("fusions", "stack")
    active = mode in ("graph", "stack")
    require((graph is not None) == active and (fusions is not None) == fused, "wrong intervention")
    extra = 0
    if active:
        counts, extra = width_stats(graph, mt, fused, widths, depth)
        require(sum(counts.values()) == rounds and sum((t-1)*n for t,n in counts.items()) == drafted,
                "verification work")
        require(not timed or max(counts.values(), default=0) > 2, "no subsequent graph replay")
    if fused:
        expected = {"conv_total": 30 * rounds, "glu_total": 40 * rounds, "replayed_layers": extra,
                    "conv_host": 30 * rounds - extra, "glu_host": 40 * rounds - extra}
        require(close(fusions, expected) and (not timed or rounds > 0), "inactive verifier bank or convolution")


def gates(out):
    parity = (out / "parity.log").read_text().splitlines()
    require(len(parity) == 9 and parity[-1] == "tether_parity: ALL PASS", "drafter")
    for width, line in enumerate(parity[:-1], 1):
        match = re.fullmatch(fr"width={width} layers=5 worst_rel_to_max=(\S+) selector=\[(.+)\] PASS", line)
        require(match and 0 <= float(match[1]) <= 1e-5 and len(match[2].split(",")) == width, "selector")
    conv = (out / "conv.log").read_text().splitlines()
    glu = (out / "glu.log").read_text().splitlines()
    require(sum(x.startswith("exl3-routed\tPASS\t6 cases") for x in glu) == 1, "host reference")
    for t in range(2, 10):
        require(conv.count(f"width={t} output=exact before=exact raw=exact roll=exact") == 1, "conv")
        for rates in ("7,7,8", "7,7,10", "8,8,10", "10,10,10"):
            require(glu.count(f"rates={rates} width={t} activation=exact product=exact rows=exact "
                              "reduced=exact guards=exact") == 1, "gate/up")
    folder = out / "replay"
    require((folder / "pattern.csv").read_text().splitlines() == [f"{t},{k}" for t,k in PATTERN], "pattern")
    expected = [(r, t, k) for r, (t,k) in enumerate(PATTERN) for _ in range(k)]
    width = [t for t,_ in PATTERN]
    checks = {}
    for mt in (1, 0):
        control = None
        for mode in NAMES:
            label = f"{mode}-mt{mt}"
            f = folder / f"rewind-bit-replay-{label}.tsv"
            h = folder / f"hidden-gate-{label}.tsv"
            logits = folder / f"probe-logits-{label}.bin"
            require(logits.stat().st_size == 10 * 248320 * 4, "logits size")
            signature = digest(logits)
            if control is None:
                control = signature
            require(signature == control, "prefill changed between verifier modes")
            lines = f.read_text().splitlines()
            hidden = h.read_text().splitlines()
            for text in (lines, hidden):
                require(f"label={label}\tbinary_sha256={GATE}" in text[0] and "ngram_mapped=true" in text[0]
                        and f"seams_env={SEAMS},gdnmt={mt}" in text[2], "gate identity")
            diffs = [s.split("\t") for s in hidden if s[:1].isdigit() and s.endswith("\tfalse")]
            require(len(diffs) == 1 and diffs[0][0] == "1" and diffs[0][-3:] == ["6646","11013","false"]
                    and "# logits_argmax_agreement\t9/10" in hidden, "external golden changed")
            require([s for s in lines if s[:1].isdigit()] == [
                f"{r}\t{t}\t{k}\t{i}\ttrue" for i,(r,t,k) in enumerate(expected)
            ] and lines[-1] == "# verdict\trows=218\tmismatched=0\tfirst_bad_row=-1\tfirst_bad_round=-1\tpass=true",
                    "rewind discrepancy")
            def field(key, lines=lines):
                matches = [s.split("=",1)[1] for s in lines if s.startswith(f"# {key}=")]
                require(len(matches) <= 1, f"duplicate {key}")
                return json.loads(matches[0]) if matches else None
            graph, fused = field("verify_graph"), field("verify_fusions")
            check_work(mode, bool(mt), graph, fused, len(width), sum(width)-len(width), 8, width, True)
            checks[label] = {"logits": signature, "rewind": digest(f), "hidden": digest(h), "graph": graph,
                             "fusions": fused, "golden": "9/10"}
    return checks


def schedule(data, rep):
    short, history, _, _ = data
    def setting(row, index):
        return dict(row, cutoff=0.35, verify_graph=bool(index & 1), verify_fusions=bool(index & 2))
    for i, row in enumerate(short[:10] + history):
        yield setting(dict(row, kind="warm"), (i+rep) % 4)
    for panel in ((history, short[10:]) if rep % 2 else (short[10:], history)):
        for i, row in enumerate(panel):
            for index in ORDER[(i+rep) % 4]:
                yield setting(row, index)


def parse(rows, requests, data, arm):
    short, history, refs, traces = data
    cfg, *rows = rows
    tether = arm == "tether"
    depth = 4 if tether else 3
    require(cfg["kind"] == "config" and cfg["depth"] == depth and cfg["chunk"] == 128
            and cfg["exl3_trunk_bf16"] and cfg["tf32_override"] is None and cfg["seams"] == SEAMS
            and cfg["mtp_loaded"] is (not tether) and cfg["mtp_defer"] is False
            and cfg["drafter"] == ("tether-v4" if tether else "mtp")
            and cfg["draft_width"] == 248320 and cfg["tokens_in_vocab"] == 248077
            and cfg["target_pool_bytes"]["used"] == (20291052168 if tether else 21014973064)
            and cfg["loaded_pool_bytes"]["used"] == (21078181128 if tether else 21014973064), "configuration")
    require(len(rows) == len(requests) == 144, "request coverage")
    groups = defaultdict(dict)
    for req, row in zip(requests, rows, strict=True):
        name, stats = req["name"], row["spec"]
        mode = NAMES[int(req["verify_graph"]) + 2 * int(req["verify_fusions"])]
        require(all(row[k] == refs[name][k] for k in ("name","prompt","processed","stop","tokens"))
                and row["kind"] == req["kind"] and row["prompt"] == len(req["ids"])
                and row["capacity"] == row["prompt"] + req["limit"] + depth + 4, name)
        require(not stats["adaptive"] and stats["fixed_cost"] is None
                and math.isclose(stats["cutoff"], .35, abs_tol=1e-6) and not stats.get("draft_graph"), "policy")
        timed = req["kind"] != "warm"
        check_work(mode, True, stats["verify_graph"], stats["verify_fusions"],
                   stats["rounds"] - stats["zero_draft_rounds"], stats["drafted"], depth,
                   [k+1 for _,k in stats["block_widths"]] if tether else None, timed)
        if not timed:
            continue
        require(0 < elapsed(row) <= row["wall_s"] and stats["verify_ms"] > 0, "timing")
        counters(dict(row, spec=dict(stats, draft_graph=False, draft_graph_rounds=0)), depth,
                 traces[name[:-1]] if tether and req["kind"] == "speed" else None)
        batch = groups[req["kind"], mode]
        require(name not in batch, "duplicate observation")
        batch[name] = row
    for panel, expected in (("speed", short[10:]), ("suite", history)):
        for mode in NAMES:
            actual = groups[panel, mode]
            require(set(actual) == {r["name"] for r in expected}, "incomplete pair")
            for key, row in actual.items():
                same_path(row, groups[panel, "eager"][key])
    return groups


def contrasts(groups, intervals):
    summary = {}
    for baseline in ("graph", "eager", "fusions"):
        pair = {(a, p, m == "stack"): v for (a,p,m),v in groups.items() if m in (baseline,"stack")}
        summary[baseline] = compare(pair, intervals)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "binary", "model", "tether", "out"):
        ap.add_argument(field, type=Path)
    ap.add_argument("--recheck", action="store_true")
    a = ap.parse_args()
    require(__debug__, "trace checks require assertions")
    if not a.recheck:
        require(digest(a.binary) == IDS, "probe binary")
    data = inputs(a.root)
    report = {"gates": gates(a.out), "launches": {}}
    groups = defaultdict(list)
    last = 0
    needed = {"mtp","tether"}
    for rep in range(5):
        for arm in (("mtp", "tether") if rep % 2 else ("tether", "mtp")):
            if arm not in needed:
                continue
            stem = f"{rep}-{arm}"
            req = list(schedule(data, rep))
            src, raw, log, meta = [a.out / f"{stem}.{s}" for s in ("input.jsonl","jsonl","log","time.json")]
            if not a.recheck:
                cmd = [str(a.binary.resolve()), str(a.model), "4" if arm == "tether" else "3", "128"]
                if arm == "tether":
                    cmd += ["--tether", str(a.tether)]
                with src.open("x") as f:
                    for r in req:
                        print(json.dumps(r), file=f)
                start = time.time_ns()
                with src.open("rb") as inp, raw.open("xb") as dst, log.open("xb") as err:
                    proc = subprocess.run(cmd, stdin=inp, stdout=dst, stderr=err, timeout=780, check=False)
                with meta.open("x") as f:
                    json.dump({"start_ns": start, "end_ns": time.time_ns(), "binary": digest(a.binary),
                               "status": proc.returncode, "command": cmd}, f)
                proc.check_returncode()
            require(read(src) == req, "pair order")
            info = json.loads(meta.read_bytes())
            cmd = info["command"]
            require(info["status"] == 0 and info["binary"] == IDS and last < info["start_ns"] < info["end_ns"]
                    and cmd[2:4] == ["4" if arm == "tether" else "3","128"]
                    and (len(cmd) == 6 and cmd[4] == "--tether" if arm == "tether" else len(cmd) == 4),
                    "process identity or time")
            last = info["end_ns"]
            report["launches"][stem] = {"start_ns": info["start_ns"], "end_ns": last,
                                        "sha256": {p.name:digest(p) for p in (src,raw,log,meta)}}
            for (panel,mode), series in parse(read(raw), req, data, arm).items():
                cell = groups[arm,panel,mode]
                if cell:
                    for k,r in series.items():
                        same_path(r,cell[0][k])
                cell.append(series)
                print(stem, panel, mode, json.dumps(measure(series)), flush=True)
        if rep == 2:
            report["first_three"] = contrasts(groups, False)
            needed = {k.split(":")[0] for v in report["first_three"].values() for k,r in v.items()
                      if r["escalate"]}
            if not needed:
                break
    report["verdict"] = contrasts(groups, True)
    report["runs"] = {":".join(k):[measure(cell) for cell in v] for k,v in groups.items()}
    telemetry = samples(a.out / "gpu.csv")
    for v in report["launches"].values():
        window = [s for s in telemetry if v["start_ns"] <= s[0] <= v["end_ns"]]
        require(telemetry[0][0] <= v["start_ns"] and v["end_ns"] <= telemetry[-1][0]+500000000 and window,
                "thermal coverage")
        v["temperature_c"] = [min(s[1] for s in window), max(s[1] for s in window)]
    path = a.out / "summary.json"
    if not a.recheck:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    require(close(report, json.loads(path.read_bytes())), "summary discrepancy")


if __name__ == "__main__":
    main()
