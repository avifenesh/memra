"""Replay the December 16 Ada comparisons on CPU. No weights or engine required."""

import hashlib
import json
import math
import re
import statistics as st
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import ada_cache_report as cache
import ada_conv_ab as conv
import ada_glu_ab as glu
import ada_graph_admission as admission
import ada_ple_report as ple
import ada_verify_graph as graph_check
from ada_admission import read
from ada_graph_admission import require
from ada_quality import paired, paired_choices

TOOLS = Path(__file__).resolve().parent
LANE = TOOLS.parent
DATA = LANE / "ada-1216"
TETHER = LANE / "tether"
QENGINE = DATA / "qengine"
FLOAT = DATA / "precision"
QE_LIB = "324f94ad52e79fd108ef08720b40faff04651fff784e70e44539693cbe168eb6"
GATE = "57755d7bb8bcf397da7421112d9eebc90547054606232716bcece7a04d548753"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind():
    manifest = LANE / "ada-1216.sha256"
    hashes = {line[66:]: line[:64] for line in manifest.read_text().splitlines()}
    files = {str(f.relative_to(LANE)) for f in DATA.rglob("*") if f.is_file()}
    require(files == set(hashes), "incomplete archive")
    for name, h in hashes.items():
        require(sha(LANE / name) == h, name)
    builds = DATA / "builds"
    for path in DATA.glob("*/program.sha256"):
        for row in path.read_text().splitlines():
            name = Path(row[66:]).name
            if name.endswith((".revision", ".patch")) and path.parent.name != "admission-control":
                require(sha(builds / name) == row[:64], name)
            if path.parent.name == "precision" and name == "ada_campaign.py":
                # Generation used a different driver. Keep the recorded digest;
                # replay the raw rows rather than substituting today's launcher.
                require(
                    row[:64] == "82dcf8e5d67af5998aefbb9895292b18600c90c7cca5d1e5d9e3060bac0956de",
                    "historical boundary driver",
                )
            elif name.endswith(".py") and (TOOLS / name).exists():
                require(sha(TOOLS / name) == row[:64], name)
    print("Receipts:", len(hashes))


def replay_pairs(folder, data, driver, report):
    """Use the original parsers, with portable libm tolerance only on derived floats."""
    draft = driver is admission
    groups = defaultdict(list)
    builds = {"tether", "mtp"}
    expected_order = []
    if driver is conv:
        require(conv.kernel(folder) == report["micro"] and conv.rewind(folder) == report["rewind"], "conv")
    elif not draft:
        require(graph_check.close(driver.gates(folder), report["gates"]), "kernel/replay")
    for rep in range(5):
        for arm in ("mtp", "tether") if rep % 2 else ("tether", "mtp"):
            if arm not in builds:
                continue
            stem = f"{rep}-{arm}"
            expected_order.append(stem)
            schedule = driver.schedule if driver in (conv, admission) else driver.plan
            plan = list(schedule(data, arm, rep) if draft else schedule(data, rep))
            requests = [r for _, r in plan] if draft else plan
            require(read(folder / f"{stem}.input.jsonl") == requests, stem)
            meta = json.loads((folder / f"{stem}.time.json").read_text())
            launch = report["launches"][stem]
            require(all(meta[k] == launch[k] for k in ("start_ns", "end_ns")), "clock binding")
            cells = driver.parse(folder / f"{stem}.jsonl", plan, data, arm)
            for key, group in cells.items():
                series = groups[key if draft else (arm, *key)]
                if series:
                    for name, row in group.items():
                        admission.same_path(row, series[0][name])
                series.append(group)
        if rep == 2:
            if draft:
                first = admission.decision(groups)
                require(graph_check.close(first, report["escalation"]), "escalation")
                require(any(x["reasons"] for x in first.values()), "missing extension reason")
            else:
                first = driver.compare(groups, False)
                require(graph_check.close(first, report["first_three"]), "initial three")
                builds = {k.split(":")[0] for k, v in first.items() if v["escalate"]}
                if not builds:
                    break
    require(expected_order == list(report["launches"]), "launch order")
    if draft:
        require(graph_check.close(admission.decision(groups), report["decision"]), "admission")
        require(graph_check.close(admission.paired(groups), report["paired"]), "paired admission")
        rates = {":".join(k): [driver.measure(x) for x in v] for k, v in groups.items()}
        require(graph_check.close(rates, report["rates"]), "admission rates")
    else:
        require(graph_check.close(driver.compare(groups, True), report["verdict"]), "paired verifier")
        tags = ("eager", "graph") if driver is graph_check else ("original", "fused")
        rates = {
            f"{a}:{k}:{tags[on]}": [driver.measure(x) for x in series]
            for (a, k, on), series in groups.items()
        }
        require(graph_check.close(rates, report["runs"]), "verifier rates")


def check_processes(root):
    def run(name, *args):
        p = subprocess.run(
            [sys.executable, TOOLS / f"ada_{name}.py", *args, "--recheck"],
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        return p.stdout

    speed = TETHER / "ada-integrated/published/speed"
    for target in ("published", "candidate"):
        folder = DATA / "compact" / target
        result = run(
            "compact",
            "-",
            "-",
            "-",
            TETHER / "speed.jsonl",
            TETHER / f"ada-integrated/{target}/speed",
            folder,
        )
        require(result == (folder / "summary.txt").read_text(), "compact replay")
    graph = DATA / "graph"
    result = run(
        "tether_graph", "-", "-", "-", TETHER / "speed.jsonl", root / "edges-v2/test.jsonl", speed, graph
    )
    require(result == (graph / "summary.txt").read_text(), "draft graph replay")
    pages = ple.audit(
        DATA / "ple-ab",
        TETHER / "speed.jsonl",
        speed / "speed-k0.jsonl",
        TETHER / "ada-inspect/rates.jsonl",
        DATA / "admission-control/tether4.jsonl",
        TETHER / "ada-inspect/inspect.jsonl",
    )
    print("PLE requests:", pages["requests"], "pairs:", pages["runs"])
    print("PLE intervals:", json.dumps(pages["contrasts"], sort_keys=True))
    data = admission.inputs(root)
    for name, driver in (
        ("graph-admit", admission),
        ("verify-conv", conv),
        ("verify-glu", glu),
        ("verify-graph", graph_check),
    ):
        folder = DATA / name
        report = json.loads((folder / "summary.json").read_text())
        replay_pairs(folder, data, driver, report)
        samples = ple.samples(folder / "gpu.csv")
        end, requests = 0, 0
        for stem, meta in report["launches"].items():
            require(end < meta["start_ns"] < meta["end_ns"], stem)
            end = meta["end_ns"]
            require(
                samples[0][0] < meta["start_ns"] and end <= samples[-1][0] + 500_000_000, "telemetry coverage"
            )
            for f, h in meta["sha256"].items():
                require(sha(folder / f) == h, f)
            rows = read(folder / f"{stem}.jsonl")
            require(len(rows) == 85, stem)
            requests += len(rows) - 1
        print(
            name,
            requests,
            "requests;",
            len(samples),
            "samples; temperature range",
            min(x[1] for x in samples),
            max(x[1] for x in samples),
        )
        if name == "graph-admit":
            print("Draft admission:", json.dumps(report["paired"], sort_keys=True))
        else:
            hidden = list((folder / "replay").glob("hidden-gate-*.tsv"))
            require(len(hidden) == 4, "golden coverage")
            for f in hidden:
                text = f.read_text()
                require(
                    "# logits_argmax_agreement\t9/10" in text and "\t6646\t11013\tfalse" in text,
                    "golden comparison changed",
                )
            for cell, s in report["verdict"].items():
                print(
                    cell,
                    "N",
                    s["n"],
                    "decode OFF/ON",
                    s["median_decode"],
                    "clustered gain %",
                    s["decode_rate"],
                )


def residency():
    base = DATA / "residency"
    _, *plain = read(base / "edges/plain.jsonl")
    require(len(plain) == 18, "boundary coverage")
    for name in ("plain", "t1", "t3", "t8", "d2", "d7", "mtp"):
        cfg, *rows = read(base / f"edges/{name}.jsonl")
        require(cfg["mtp_loaded"] is (name == "mtp") and not cfg["mtp_defer"], "drafter residency")
        require(len(rows) == (1 if name == "mtp" else 18), name)
        for a, b in zip(plain[: len(rows)], rows, strict=True):
            require(all(a[k] == b[k] for k in ("name", "prompt", "tokens", "stop", "processed")), name)
        print("Resident:", name, cfg["target_pool_bytes"]["used"], cfg["loaded_pool_bytes"]["used"])
    ref = read(base / "http/k0.jsonl")
    require(len(ref) == 30, "HTTP coverage")
    for depth in (2, 8):
        log = (base / f"http/k{depth}.log").read_text()
        require("drafter=tether-v4 mtp_loaded=false" in log, "HTTP residency")
        for a, b in zip(ref, read(base / f"http/k{depth}.jsonl"), strict=True):
            require(all(a[k] == b[k] for k in ("name", "stream", "n", "finish", "text_sha256")), "HTTP")


def quality():
    # All five passes must cover the very same 408 scoring prefixes.  We
    # publish the row hashes and retained-support scores, not the raw corpora.
    reference = None
    for path in (
        FLOAT / "published-bf16",
        FLOAT / "published-f32",
        FLOAT / "candidate-bf16",
        QENGINE / "plain",
        QENGINE / "int8",
    ):
        native = path.parent == FLOAT
        if native:
            audit = read(path / "audit.jsonl")
            require(len(audit) == 421 and [r["index"] for r in audit] == list(range(421)), path)
            spec = read(path / "panel.jsonl")[0]
            require(
                spec["binary"] == GATE
                and spec["seams"] == cache.SEAMS
                and spec["manifest"] == cache.TARGETS["443" if path.name.startswith("candidate") else "24gb"]
                and spec["trunk"] == path.name.split("-")[-1]
                and spec["reused_tokens"] == 741888
                and spec["vocabulary"] == 248320
                and spec["chunk"] == 128
                and spec["tf32_override"] is None,
                "precision settings",
            )
            for i, row in zip(spec["fresh_indices"], audit[409:], strict=True):
                require(
                    all(audit[121 + i][k] == row[k] for k in ("sha256", "ids_sha256", "top", "maximum")),
                    "fresh replay",
                )
            audit = audit[1:409]
        else:
            audit = read(path / "choice.audit.jsonl") + read(path / "panel.audit.jsonl")
            require(
                all(r["equality"] and r["max"] == r["token_logit"] and r["top"] == r["token"] for r in audit),
                "generated token vs debug logits",
            )
            checks = read(path / "head-check.jsonl")
            require(len(checks) == 3, "head controls")
            for i, r in enumerate(checks):
                require(
                    r["plain"] == r["plain_debug_top"] == audit[i]["token"]
                    and r["plain_sha256"] == audit[i]["row_sha256"]
                    and (r["changed"], r["plain_changed"]) == ((64, 16) if path.name == "plain" else (0, 0)),
                    "head rescore",
                )
        prefixes = [(r["ids_sha256"], r["length"]) for r in audit]
        if reference is None:
            reference = prefixes
        require(len(prefixes) == 408 and prefixes == reference, "scoring prefixes")
        scores = {}
        for task, n in (("choice", 120), ("panel", 288)):
            cfg, *rows = read(path / f"{task}.jsonl")
            require(rows.pop() == {"kind": "complete"} and len(rows) == n, task)
            if native:
                require(cfg == spec, "different dumps")
            else:
                require(
                    cfg["api"] == "qe_debug_logits"
                    and cfg["unconstrained"]
                    and not cfg["argmax_disagreements"],
                    "unrescored logits",
                )
            scores[task] = rows
        for row, (h, _) in zip(scores["choice"], prefixes[:120], strict=True):
            vals = row["scores"]
            require(
                row["input_sha256"] == h and row["letter"] == "ABCDEFGHIJ"[vals.index(max(vals))],
                "choice row",
            )
        print(
            path.name,
            "choices",
            sum(r["correct"] for r in scores["choice"]),
            "top1",
            sum(r["top1"] for r in scores["panel"]),
            "grouped KL",
            st.mean(r["kl_tail"] for r in scores["panel"]),
        )
    for a, b in (
        (FLOAT / "published-bf16", FLOAT / "published-f32"),
        (FLOAT / "published-bf16", FLOAT / "candidate-bf16"),
        (QENGINE / "plain", QENGINE / "int8"),
    ):
        paired(a / "panel.jsonl", b / "panel.jsonl")
        paired_choices(a / "choice.jsonl", b / "choice.jsonl")


def precision(controls):
    for tag, path, tail in (
        ("24gb", FLOAT / "published-first", FLOAT / "published-tail"),
        ("443", FLOAT / "candidate", None),
    ):
        info = cache.generation(controls, tag, path, tail)
        print("BF16 with float cache:", tag, sum(v["matched"] for v in info.values()), "matched")
    inputs = read(controls / "edges-v2/test.jsonl")
    groups = []
    for depth, n in ((0, 18), (2, 17)):
        path = FLOAT / f"generation/test-k{depth}.jsonl"
        cfg, *rows = read(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        require(
            len(rows) == n
            and cfg["depth"] == depth
            and not cfg["exl3_trunk_bf16"]
            and cfg["seams"] == cache.SEAMS
            and meta["binary"] == cache.BUILD
            and meta["manifest"] == cache.TARGETS["24gb"]
            and meta["inputs"] == sha(controls / "edges-v2/test.jsonl"),
            "F32 coverage",
        )
        for row, req in zip(rows, inputs[:n], strict=True):
            cache.check_row(row, req)
        groups.append(rows)
    require(
        all(
            all(a[k] == b[k] for k in ("tokens", "stop", "processed"))
            for a, b in zip(groups[0][:17], groups[1], strict=True)
        ),
        "F32 mismatch",
    )
    for path in (FLOAT / "generation/test-k2.log", FLOAT / "candidate/f32/test-k0.log"):
        log = path.read_text()
        require(
            'DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")' in log
            and "No running processes found" in log,
            "OOM evidence",
        )
    print("F32 boundaries: 18 plain, 17 MTP2; OOM on next case", inputs[17]["name"])


def qengine():
    order = ["adaptive", "plain", "mtp", "block", "fixed", "int8"]
    require((QENGINE / "status.tsv").read_text().splitlines() == [f"{k}\t0" for k in order], "arm order")
    history, math_rows = {}, {}
    for name in order:
        path = QENGINE / name
        cfg = json.loads((path / "config.json").read_bytes())
        opts = cfg["settings"]
        require(
            cfg["binary"] == QE_LIB
            and cfg["context"] == 16384
            and not cfg["kv_in_ram"]
            and cfg["arm"] == name
            and cfg["limit_after_prefill"]
            and cfg["tf32_override"] is None
            and opts["FLASH_MAX_SEQS"] == "1"
            and opts["FLASH_HEAD4R"] == ("0" if name == "int8" else "16")
            and opts["FLASH_DFLASH"] == str(int(name in ("adaptive", "fixed", "block"))),
            "QEngine config",
        )
        log = (QENGINE / f"{name}.log").read_text()
        require(
            "40960 of 40960 routed groups on the device" in log and "n-gram table INT8 mapped" in log,
            "residency",
        )
        if name == "adaptive":
            require(log.count("DFlash2 -> MTP") == 69 and log.count("MTP -> DFlash2") == 50, "switches")
        if name in ("block", "fixed"):
            require(opts["FLASH_DFLASH_MODE"] == "1" and opts["FLASH_LOOKUP"] == "0", "block mode")
        if name == "fixed":
            require(opts["FLASH_DFLASH_B"] == "6" and opts["FLASH_DFLASH_ADAPT"] == "0", "fixed depth")
        depth = 0 if name in ("int8", "plain") else 2
        for suite, src in (("speed", TETHER / "speed.jsonl"), ("history", TETHER / "ada-cross/inputs.jsonl")):
            if suite == "speed" and name == "plain" or suite == "history" and name in ("fixed", "int8"):
                continue
            meta, *rows = read(path / f"{suite}-k{depth}.jsonl")
            require(meta == dict(cfg, depth=depth, inputs=sha(src)), "input binding")
            for req, row in zip(read(src), rows, strict=True):
                step, n = row["step_tokens"], row["processed"]
                require(
                    row["name"] == req["name"]
                    and row["prompt"] == len(req["ids"])
                    and row["kind"] == req["kind"]
                    and not row["cached"]
                    and not row["after_stop"]
                    and len(row["tokens"]) + int(row["stop"] is not None) == n <= req["limit"]
                    and (row["stop"] == n - 1 if row["stop"] is not None else n == req["limit"])
                    and 0 < row["ttft_s"] <= row["wall_s"]
                    and math.isclose(row["decode_s"], row["wall_s"] - row["ttft_s"]),
                    req["name"],
                )
                require(
                    len(step) == row["rounds"]
                    and sum(step) == n - 1 == len(step) + row["neural_accepted"] + row["lookup_accepted"]
                    and all(x > 0 for x in step)
                    and 0 <= row["neural_accepted"] <= row["neural_drafted"]
                    and 0 <= row["lookup_accepted"] <= row["lookup_drafted"]
                    and (name == "mtp" or not row["lookup_drafted"])
                    and (depth or not row["neural_drafted"]),
                    "step accounting",
                )
            timed = rows[10:]
            require(
                len(timed) == (16 if suite == "speed" else 14) and all(r["stop"] is None for r in timed),
                "incomplete budget",
            )
            if suite == "speed":
                require(
                    all(
                        a["tokens"] == b["tokens"]
                        for a, b in zip(timed[:8], reversed(timed[8:]), strict=True)
                    ),
                    "repeatability",
                )
            else:
                history[name] = timed
            print(
                "QEngine",
                name,
                suite,
                "N",
                len(timed),
                "decode, wall, median TTFT ms",
                st.geometric_mean((r["processed"] - 1) / r["decode_s"] for r in timed),
                st.geometric_mean(r["processed"] / r["wall_s"] for r in timed),
                st.median(r["ttft_s"] for r in timed) * 1000,
            )
        if name in ("adaptive", "mtp", "int8"):
            rows = read(path / "math.jsonl")
            require(
                len(rows) == 40
                and all(
                    r["limit"] == 1024 and r["stop"] == r["processed"] - 1 and r["final_answer"] for r in rows
                ),
                "unscored math",
            )
            math_rows[name] = [(r["name"], r["input_sha256"]) for r in rows]
            print("QEngine", name, "strict math", sum(r["correct"] for r in rows), "of 40")
    require(math_rows["adaptive"] == math_rows["mtp"] == math_rows["int8"], "math input order")
    for name in ("adaptive", "block", "mtp"):
        require(
            all(a["tokens"] != b["tokens"] for a, b in zip(history[name], history["plain"], strict=True)),
            "history equality",
        )
    # Post hoc diagnostic: condition on the same output and same work.
    pairs = [
        (a, b)
        for a, b in zip(history["adaptive"], history["block"], strict=True)
        if a["tokens"] == b["tokens"]
    ]
    keys = (
        "name",
        "processed",
        "rounds",
        "step_tokens",
        "neural_drafted",
        "neural_accepted",
        "lookup_drafted",
        "lookup_accepted",
    )
    require(len(pairs) == 8 and all(a[k] == b[k] for a, b in pairs for k in keys), "matched histories")
    for arm, rows in zip(("adaptive", "block"), zip(*pairs, strict=True), strict=True):
        rounds = sum(r["rounds"] for r in rows)
        print(
            "Matched histories",
            arm,
            len(rows),
            "requests,",
            sum(r["processed"] for r in rows),
            "tokens,",
            rounds,
            "rounds, median TTFT and pooled decode ms/round:",
            st.median(r["ttft_s"] for r in rows) * 1000,
            1000 * sum(r["decode_s"] for r in rows) / rounds,
        )
    retrieved = read(QENGINE / "adaptive/short-retrieval-k2.decoded.jsonl")[2:]
    require(
        [r["prompt"] for r in retrieved] == [3049, 14549]
        and all(
            re.findall(r"\bVX-\d+\b", r["text"]) == ["VX-734921"] and r["retrieved"] and not r["correct"]
            for r in retrieved
        ),
        "retrieval",
    )


def main():
    require(__debug__, "enable assertions for the archived checkers")
    bind()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        linked = {
            "warmed/speed.jsonl": TETHER / "speed.jsonl",
            "cross-1": TETHER / "ada-cross",
            "inspect-3": TETHER / "ada-inspect",
            "results-1": TETHER / "ada-integrated",
            "edges-v2": DATA / "controls",
            "inputs": DATA / "controls",
        }
        for name, src in linked.items():
            link = root / name
            link.parent.mkdir(exist_ok=True, parents=True)
            link.symlink_to(src, target_is_directory=src.is_dir())
        residency()
        check_processes(root)
        precision(root)
        quality()
        qengine()
    print("Ada follow-up replay passed.")


if __name__ == "__main__":
    main()
