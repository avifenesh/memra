"""Replay K4 admission on archived greedy paths. CPU only; no engine or model."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import statistics as st

from ada_graph_admission import elapsed, read, require, same_path
import ada_ple_ab as ple
from ada_tether_inspect import f32, inspect, rate
import ada_verify_graph as verifier


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "ada-policy/summary.json"
PINS = {
    "tether.sha256": "a184dbddaaeb1e4fd75872b54340cfdc1cf10160220d17a167ceb81b5ac41db4",
    "ada-1216.sha256": "f3919c54547e49df711d1481b716aff7b8213a62839b92a816d6a01daf953b9c",
}
POLICIES = ("q35", "fixed", "q15", "cost4.5", "rate", "all-cut", "visited-cut", "all-rate", "visited-rate")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes(path):
    return {line[66:]: line[:64] for line in path.read_text().splitlines()}


def bind():
    checked = {}
    for filename, h in PINS.items():
        path = ROOT / filename
        require(digest(path) == h, filename)
        checked.update(hashes(path))
    used = {}

    def file(name):
        path = ROOT / name
        require(digest(path) == checked[name], name)
        used[name] = checked[name]
        return path

    for base in ("tether/ada-inspect", "ada-1216/verify-graph", "ada-1216/ple-ab", "ada-1216/admission-control"):
        program = hashes(file(f"{base}/program.sha256"))
        require(program["target/MANIFEST.sha256"] ==
                "4e8f6e748ae644b773321b11501eb954c24095cdac506a6bba83fc08dbaf4571", "target")
        require(program["tether/model.safetensors"] ==
                "608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e", "Tether")
        for name in program:
            if name.endswith(".py"):
                require(digest(ROOT / "tools" / name) == program[name], name)
    return file, used


def load(file):
    short = read(file("tether/speed.jsonl"))
    suites = read(file("tether/ada-cross/inputs.jsonl"))
    require(len(short) == 26 and len(suites) == 24 and suites[:10] == short[:10], "panels")
    require(len({tuple(x["ids"]) for x in short[10:18] + suites[10:]}) == 22, "overlapping prompts")
    plain = read(file("tether/ada-integrated/published/speed/speed-k0.jsonl"))[1:]
    history = read(file("tether/ada-cross/plain.jsonl"))[1:]
    refs = {r["name"]: r for r in plain + history[10:]}
    require(len(refs) == 40, "plain references")
    observed = read(file("tether/ada-inspect/inspect.input.jsonl"))
    require(observed == [dict(c, inspect=True) for c in short[10:18]], "inspection prompts")
    cfg, *rows = read(file("tether/ada-inspect/inspect.jsonl"))
    require(cfg["drafter"] == "tether-v4" and cfg["depth"] == 4 and cfg["chunk"] == 128
            and cfg["target_pool_bytes"]["used"] == 20291052168 and cfg["loaded_pool_bytes"]["used"] == 21078181128
            and cfg["exl3_trunk_bf16"] and cfg["tf32_override"] is None
            and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0", "inspection program")
    traces = {}
    for request, row in zip(observed, rows, strict=True):
        name = request["name"]
        require(row["name"] == name and row["tokens"] == refs[name]["tokens"] and row["stop"] is None
                and inspect(row, 4)["anchors"] == 191, "inspection reference")
        traces[name[:-1]] = row["inspection"]
    for request in short[10:] + suites[10:]:
        ref = refs[request["name"]]
        require(len(request["ids"]) == ref["prompt"] and ref["kind"] == request["kind"]
                and request["limit"] == ref["processed"] == len(ref["tokens"]) and ref["stop"] is None, "budget")
    for left, right in zip(short[10:18], reversed(short[18:]), strict=True):
        require(left["ids"] == right["ids"] and left["name"][:-1] == right["name"][:-1]
                and refs[left["name"]]["tokens"] == refs[right["name"]]["tokens"], "reverse pass")
    data = short, suites[10:], refs, traces
    report = json.loads(file("ada-1216/verify-graph/summary.json").read_bytes())
    groups = defaultdict(list)
    for rep in range(3):
        requests = list(verifier.plan(data, rep))
        for arm in ("tether", "mtp"):
            stem = f"ada-1216/verify-graph/{rep}-{arm}"
            require(read(file(stem + ".input.jsonl")) == requests, "graph request order")
            cells = verifier.parse(file(stem + ".jsonl"), requests, data, arm)
            for (panel, active), group in cells.items():
                mode = "graph" if active else "eager"
                series = groups[arm, panel, mode]
                if series:
                    for key in group:
                        same_path(group[key], series[0][key])
                require(verifier.close(verifier.measure(group), report["runs"][f"{arm}:{panel}:{mode}"][rep]),
                        "graph controls")
                series.append(group)
    for panel in ("speed", "suite"):
        for arm in ("tether", "mtp"):
            for key, row in groups[arm, panel, "graph"][0].items():
                if key.endswith("-0"):
                    same_path(row, groups[arm, panel, "graph"][0][key[:-1] + "1"])
    return rows, groups, data


def survival(q):
    score = 1.
    result = []
    for value in q:
        require(math.isfinite(value) and 0 < value <= 1, "invalid confidence")
        score = f32(score * f32(value))
        result.append(score)
    return tuple(result)


@dataclass(frozen=True)
class Anchor:
    scores: tuple
    slots: tuple
    matches: int
    unary: bool
    covered: bool
    miss_rank: int | None


def anchors(row):
    """Index by tokens emitted. The last prediction has a label but no room for a bonus."""
    result = [None]
    tokens = row["tokens"]
    for pos, item in enumerate(row["inspection"], 1):
        truth = tokens[pos:pos + 4]
        matched = next((j for j, token in enumerate(truth) if item["path"][j] != token), len(truth))
        rank = None
        if matched < len(truth):
            ids = item["candidates"][16 * matched:16 * (matched + 1)]
            rank = ids.index(truth[matched]) + 1 if truth[matched] in ids else 0
        result.append(Anchor(survival(item["q"])[:len(truth)], tuple(item["q"]), matched,
                             truth[0] == item["candidates"][0], truth[0] in item["candidates"][:16], rank))
    require(len(result) == len(tokens), "anchor count")
    return result


@dataclass(frozen=True)
class Step:
    pos: int
    proposed: int
    kept: int
    accepted: int

    @property
    def end(self):
        return self.pos + self.accepted + 1


def walk(path, choose):
    steps = []
    pos = 1
    while pos < len(path) - 1:
        item = path[pos]
        n = min(4, len(path) - pos - 1)
        k = choose(item.scores[:n], item.slots[:n])
        require(type(k) is int and 1 <= k <= n, "invalid admission")
        step = Step(pos, n, k, min(k, item.matches))
        steps.append(step)
        pos = step.end
    if pos == len(path) - 1:
        steps.append(Step(pos, 0, 0, 0))
    require(steps[-1].end == len(path), "short replay")
    return steps


def audit(steps, row):
    s = row["spec"]
    check = ([(v.proposed, v.kept) for v in steps if v.kept], [v.end for v in steps],
             [sum(v.kept > 0 and v.accepted == i for v in steps) for i in range(5)])
    require(check == ([tuple(x) for x in s["block_widths"]], [p for p, _ in s["round_wall_ms"]], s["accept_hist"]),
            "admission or boundary mismatch")
    require(sum(not v.kept for v in steps) == s["plain_steps"] and len(check[0]) == s["rounds"]
            and sum(v.kept for v in steps) == s["drafted"] and sum(v.accepted for v in steps) == s["accepted"]
            and sum(v.kept < v.proposed for v in steps) == s["guard_stops"], "counter mismatch")


def prefix(scores, cutoff):
    return max(1, next((j for j, p in enumerate(scores) if p < f32(cutoff)), len(scores)))


def measured_controls(file, data, walks):
    """Cross-check the simulator on older, separate hardware runs; exclude cold-page requests."""
    short, _, refs, _ = data
    cfg, *prior = read(file("ada-1216/admission-control/tether4.jsonl"))
    require(cfg["drafter"] == "tether-v4" and cfg["depth"] == 4 and cfg["loaded_pool_bytes"]["used"] == 21078181128,
            "q15 control")
    inputs = read(file("ada-1216/admission-control/tether4.input.jsonl"))
    earlier = defaultdict(dict)
    for req, row in zip(inputs, prior, strict=True):
        if req["kind"] != "speed" or req["adaptive"] or req["cutoff"] not in (.15, .35):
            continue
        name = req["name"]
        tag = "q15" if req["cutoff"] == .15 else "q35"
        require(dict(next(c for c in short if c["name"] == name), adaptive=False, cutoff=req["cutoff"]) == req
                and name == row["name"] and row["tokens"] == refs[name]["tokens"] and not row["spec"]["adaptive"]
                and req["cutoff"] == row["spec"]["cutoff"] and name not in earlier[tag], "admission reference")
        audit(walks[tag][name[:-1]], row)
        earlier[tag][name] = elapsed(row)
    require(len(earlier["q15"]) == len(earlier["q35"]) == 16, "q15 coverage")
    gain15 = 100 * math.expm1(st.mean(math.log(earlier["q35"][k] / v) for k, v in earlier["q15"].items()))
    times = defaultdict(lambda: defaultdict(list))
    for rep in range(5):
        stem = f"ada-1216/ple-ab/rep{rep}-off"
        cfg, *rows = read(file(stem + ".jsonl"))
        requests = read(file(stem + ".input.jsonl"))
        require(cfg["mtp_loaded"] is False and cfg["drafter"] == "tether-v4" and cfg["depth"] == 4, "PLE control")
        for (phase, policy, case), row, req in zip(ple.schedule(short, rep, False), rows, requests, strict=True):
            if phase != "admission":
                continue
            name = case["name"]
            require(req == dict(case, cutoff=.35 if policy == "q35" else 0., ple_prefetch=False,
                                fixed_cost=4.5 if policy == "cost4.5" else None), "primed inputs")
            require(name == row["name"] and row["tokens"] == refs[name]["tokens"] and not row["spec"]["adaptive"]
                    and not row["spec"]["bonus_ple"]["prefetch"] and row["spec"]["cutoff"] == req["cutoff"]
                    and row["spec"]["fixed_cost"] == req["fixed_cost"], "primed control")
            audit(walks[policy][name[:-1]], row)
            times[policy][name[:-1]].append(elapsed(row))
    require(len(times) == 3 and all(len(t) == 8 and all(len(v) == 10 for v in t.values()) for t in times.values()),
            "primed pairs")
    gains = {}
    for tag, samples in times.items():
        ratios = [math.log(a / b) for key, v in samples.items() for a, b in zip(times["q35"][key], v, strict=True)]
        gains[tag] = 100 * math.expm1(st.mean(ratios))
    return dict(primed_five_processes=gains, earlier_single_process_q15=gain15)


def temperatures(file):
    result = {}
    for experiment in ("verify-graph", "ple-ab"):
        base = "ada-1216/" + experiment
        require("RTX 4090" in file(base + "/device.csv").read_text(), "device")
        with file(base + "/gpu.csv").open() as source:
            sample = csv.reader(source)
            require(next(sample)[0] == "timestamp", "telemetry")
            temps = [float(row[1]) for row in sample]
        require(temps and all(math.isfinite(t) for t in temps), "missing temperature")
        result[experiment] = dict(n=len(temps), celsius=[min(temps), max(temps)])
    return result


def cost_model(history):
    """Round timestamp differences, including draft, verification and any rewind."""
    cells = defaultdict(list)
    for group in history:
        require(len(group) == 14, "cost panel")
        for row in group.values():
            require(row["kind"] == "suite", "short prompt in cost panel")
            s = row["spec"]
            last, pos, seen = s["first_token_ms"], 1, Counter()
            widths = s["block_widths"] + [[0, 0]] * s["plain_steps"]
            for (_, k), (end, now) in zip(widths, s["round_wall_ms"], strict=True):
                require(math.isfinite(now) and now > last and pos < end <= pos + k + 1, "invalid round")
                cells[k, min(seen[k], 2), end == pos + k + 1].append(now - last)
                pos, last = end, now
                seen[k] += 1
            require(pos == row["processed"] and 0 <= row["wall_s"] * 1000 - last < 1, "time coverage")
    require(len(cells) == 25 and sum(map(len, cells.values())) == 2461 * len(history), "incomplete prices")
    return {key: st.median(v) for key, v in cells.items()}, {
        f"{k}:{phase}:{int(full)}": [len(v), st.median(v)] for (k, phase, full), v in sorted(cells.items())
    }


def logit(p):
    x = max(1e-5, min(1 - 1e-5, p))
    return math.log(x / (1 - x))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def fit(observations):
    """Newton updates for logistic recalibration, unit ridge toward (intercept=0, slope=1)."""
    samples = [(logit(p), int(y)) for p, y in observations]
    require(len(samples) > 100, "insufficient training")
    a, b = 0., 1.
    for _ in range(32):
        ga, gb, aa, ab, bb = a, b - 1, 1., 0., 1.
        for x, y in samples:
            p = sigmoid(a + b * x)
            w = p * (1 - p)
            ga += p - y
            gb += (p - y) * x
            aa += w
            ab += w * x
            bb += w * x * x
        if max(abs(ga), abs(gb)) < 1e-8:
            return a, b
        det = aa * bb - ab * ab
        a, b = a - (ga * bb - gb * ab) / det, b - (gb * aa - ga * ab) / det
    raise ValueError("calibration did not converge")


def calibrated(scores, coefficients):
    if coefficients is None:
        return scores
    out = []
    for p, (a, b) in zip(scores, coefficients[:len(scores)], strict=True):
        out.append(min(out[-1] if out else 1., sigmoid(a + b * logit(p))))
    return out


def labels(path, starts):
    for pos in sorted(starts):
        n = min(4, len(path) - pos - 1)
        if n:
            item = path[pos]
            yield item.scores[:n], item.matches


def train(train_paths, visits):
    pairs = [[] for _ in range(4)]
    for name, path in train_paths.items():
        for scores, hits in labels(path, visits[name] if visits is not None else range(1, len(path))):
            for j, p in enumerate(scores):
                pairs[j].append((p, j < hits))
    return [fit(column) for column in pairs]


def folds(paths, visits):
    coefficients, loss = {}, defaultdict(list)
    for name, path in paths.items():
        training = {k: v for k, v in paths.items() if k != name}
        require(len(training) == 7, "fold membership")
        coefficients[name] = {
            "all": train(training, None),
            "visited": train(training, visits),
        }
        for scores, hits in labels(path, visits[name]):
            for mode, params in {"raw": None, **coefficients[name]}.items():
                for j, p in enumerate(calibrated(scores, params)):
                    loss[mode, j].append((p, j < hits, (p - int(j < hits)) ** 2))
    report = {}
    for (mode, j), rows in loss.items():
        report.setdefault(mode, []).append(dict(prefix=j + 1, n=len(rows), hits=sum(y for _, y, _ in rows),
                                                mean=st.mean(p for p, _, _ in rows),
                                                brier=st.mean(v for _, _, v in rows)))
    return coefficients, report


def step_rate(scores, costs):
    """Rank widths without access to realized hits or any future anchor."""
    expected, best, chosen = 1., 0., 1
    for k, p in enumerate(scores, 1):
        expected += p
        ms = p * costs[k, 2, True] + (1 - p) * costs[k, 2, False]
        if expected / ms > best:
            best, chosen = expected / ms, k
    return chosen


def choose(tag, scores, slots, params, costs):
    require(tag in POLICIES, "unknown policy")
    if tag == "fixed":
        return len(scores)
    if tag == "q15":
        return prefix(scores, .15)
    if tag == "cost4.5":
        return rate(slots, 4.5)
    scores = calibrated(scores, params.get(tag.split("-")[0]))
    return step_rate(scores, costs) if tag.endswith("rate") else prefix(scores, .35)


def price(steps, costs):
    seen, total = Counter(), 0.
    for step in steps:
        k = step.kept
        total += costs[k, min(seen[k], 2), step.accepted == k]
        seen[k] += 1
    return total


def oracle(path, costs):
    """Infeasible foresight: minimum time and minimum iterations, separately."""
    @lru_cache(None)
    def solve(pos, visits):
        if pos == len(path):
            return 0., 0
        if pos == len(path) - 1:
            return costs[0, 0, True], 1
        fastest, fewest = math.inf, len(path)
        for k in range(1, min(4, len(path) - pos - 1) + 1):
            kept = min(k, path[pos].matches)
            before = visits[k - 1]
            after = visits[:k - 1] + (min(before + 1, 2),) + visits[k:]
            ms, n = solve(pos + kept + 1, after)
            fastest = min(fastest, costs[k, before, kept == k] + ms)
            fewest = min(fewest, 1 + n)
        return fastest, fewest

    result = solve(1, (0,) * 4)
    solve.cache_clear()
    return result


def iteration_floor(path, perfect_tail=False):
    """Independent shortest path. Optionally grant every shortened block all its hits."""
    n = len(path)
    distance = [n] * (n + 1)
    distance[1] = 0
    for pos in range(1, n):
        width = min(4, n - pos - 1)
        hits = width if perfect_tail and width < 4 else min(width, path[pos].matches)
        for next_pos in range(pos + 1 + int(hits > 0), pos + 2 + hits):
            distance[next_pos] = min(distance[next_pos], distance[pos] + 1)
    return distance[n]


def summarize(steps, costs):
    return dict(rounds=sum(bool(x.kept) for x in steps), computed=sum(x.proposed for x in steps),
                admitted=sum(x.kept for x in steps), accepted=sum(x.accepted for x in steps),
                tails=sum(not x.kept for x in steps), ms=price(steps, costs),
                widths="".join(str(x.kept) for x in steps))


def exposure(paths, q35, mtp):
    total, shared, missed, by_slot, per_prompt = defaultdict(Counter), Counter(), Counter(), Counter(), {}
    for name, path in paths.items():
        starts = {s.pos for s in q35[name] if s.kept}
        for i, x in enumerate(path[1:], 1):
            tags = ("all", "visited" if i in starts else "skipped")
            for tag in tags:
                total[tag].update(n=1, covered=x.covered, unary=x.unary, hits=x.matches > 0, confidence=x.scores[0])
        # Compare output increments, not MTP accept counters. The final
        # accepted MTP token can exhaust the budget before a bonus is emitted.
        pos, increments = 1, {}
        for end, _ in mtp[name + "0"]["spec"]["round_wall_ms"]:
            increments[pos] = end - pos
            pos = end
        local = Counter()
        for s in q35[name]:
            if not s.kept or s.pos not in increments:
                continue
            m = increments[s.pos]
            maximum = 1 + min(path[s.pos].matches, s.proposed)
            gap = m - (s.accepted + 1)
            local["starts"] += 1
            local["tether_ahead" if gap < 0 else "mtp_ahead" if gap > 0 else "tie"] += 1
            if gap > 0:
                local["output_deficit"] += gap
                local["recoverable_tokens"] += min(maximum, m) - (s.accepted + 1)
                if maximum >= m:
                    local["recoverable_starts"] += 1
                else:
                    local["path_short"] += 1
                    item = path[s.pos]
                    require(item.miss_rank is not None and item.matches < s.proposed, "unexplained deficit")
                    missed[str(item.miss_rank) if item.miss_rank else "absent"] += 1
                    by_slot[str(item.matches + 1)] += 1
        shared.update(local)
        per_prompt[name] = dict(local, mtp_rounds=len(increments), tether_iterations=len(q35[name]),
                                shortest_path=iteration_floor(path), perfect_short_tail=iteration_floor(path, True))
    for x in total.values():
        x["confidence"] /= x["n"]
    require(sum(missed.values()) == sum(by_slot.values()) == shared["path_short"], "unattributed miss")
    return dict(first_slot=dict(total), shared=shared, first_miss_unary_rank=missed, first_miss_slot=by_slot,
                per_prompt=per_prompt)


def contrast(left, right):
    require(left.keys() == right.keys() and len(left) == 8, "prompt balance")
    logs = [math.log(left[k] / right[k]) for k in sorted(left)]
    rng = Random(1216)
    draws = sorted(sum(rng.choices(logs, k=8)) / 8 for _ in range(20000))
    return dict(gain_pct=100 * math.expm1(st.mean(logs)), positive=sum(x > 0 for x in logs),
                ci95_pct=[100 * math.expm1(draws[i]) for i in (499, 19499)])


def panel(paths, params, controls, groups, mode):
    hist = groups["tether", "suite", mode]
    costs, table = cost_model(hist)
    choices, estimates = {}, {}
    for tag in POLICIES:
        choices[tag] = {}
        for name, path in paths.items():
            def select(scores, slots, tag=tag, name=name):
                return choose(tag, scores, slots, params[name], costs)
            steps = controls[tag][name] if tag in controls else walk(path, select)
            choices[tag][name] = summarize(steps, costs)
        estimates[tag] = {k: x["ms"] for k, x in choices[tag].items()}
    lower = {name: oracle(path, costs) for name, path in paths.items()}
    require(all(n == iteration_floor(paths[k]) for k, (_, n) in lower.items()), "iteration floor mismatch")
    reference = estimates["q35"]
    rows = {}
    for tag, stats in choices.items():
        totals = {key: sum(s[key] for s in stats.values()) for key in ("rounds", "computed", "admitted", "accepted", "tails")}
        require(totals["rounds"] + totals["tails"] + totals["accepted"] == 1528, "incomplete output")
        require(all(s["ms"] >= lower[k][0] - 1e-8 and s["rounds"] + s["tails"] >= lower[k][1]
                    for k, s in stats.items()), "impossible oracle")
        rows[tag] = dict(**totals, **contrast(reference, estimates[tag]), prompts=stats, by_cost_rep=[])
    for group in hist:
        c, _ = cost_model([group])
        for tag in POLICIES:
            ratios = []
            for name, path in paths.items():
                def select(scores, slots, tag=tag, name=name, c=c):
                    return choose(tag, scores, slots, params[name], c)
                steps = controls[tag][name] if tag in controls else walk(path, select)
                ratios.append(math.log(price(controls["q35"][name], c) / price(steps, c)))
            rows[tag]["by_cost_rep"].append(100 * math.expm1(st.mean(ratios)))
    # The same eight repeated prompts are timing checks, never new labels.
    actual = {}
    for arm in ("tether", "mtp"):
        series = groups[arm, "speed", mode]
        actual[arm] = {k: st.median(1000 * elapsed(run[k + str(i)]) for run in series for i in (0, 1))
                       for k in paths}
    errors = {k: 100 * (reference[k] / actual["tether"][k] - 1) for k in paths}
    return dict(prices=table, policies=rows, control_error_pct=errors,
                actual_ms=actual, actual_mtp_vs_tether=contrast(actual["tether"], actual["mtp"]),
                oracle=dict(prompts=lower, min_iterations=sum(n for _, n in lower.values()),
                            **contrast(reference, {k: v[0] for k, v in lower.items()})))


def run():
    require(__debug__, "archived checks require assertions")
    file, used = bind()
    raw, groups, data = load(file)
    paths = {r["name"][:-1]: anchors(r) for r in raw}
    controls = {tag: {} for tag in ("q35", "fixed", "q15", "cost4.5")}
    for name, path in paths.items():
        for tag in controls:
            controls[tag][name] = walk(path, lambda scores, slots, tag=tag: choose(tag, scores, slots, {}, None))
        for mode in ("eager", "graph"):
            for group in groups["tether", "speed", mode]:
                for suffix in "01":
                    audit(controls["q35"][name], group[name + suffix])
    require(sum(len(s) for s in controls["q35"].values()) == 693, "q35 iteration count")
    primed = measured_controls(file, data, controls)
    q35 = controls["q35"]
    visits = {k: {s.pos for s in v if s.kept} for k, v in q35.items()}
    coeff, losses = folds(paths, visits)
    return dict(manifests=PINS, inputs=used, telemetry=temperatures(file), calibration=coeff, held_out=losses,
                exposure=exposure(paths, q35, groups["mtp", "speed", "graph"][0]),
                measured_control_gains_pct=primed,
                **{mode: panel(paths, coeff, controls, groups, mode) for mode in ("eager", "graph")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="write to a new file instead of checking the stored replay")
    args = parser.parse_args()
    # Serialize tuples as arrays before comparing to a JSON receipt.
    raw = json.dumps(run(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.record:
        with args.record.open("x") as out:
            out.write(raw)
    else:
        require(verifier.close(json.loads(raw), json.loads(RECEIPT.read_bytes())), "policy replay differs")
    result = json.loads(raw)
    print("CPU replay on eight unique short prompts. Estimated relative rates only.")
    print("First slot:", result["exposure"]["first_slot"])
    print("Same starts:", result["exposure"]["shared"])
    for mode in ("eager", "graph"):
        print(mode, "rounds admitted accepted tails gain_pct prompt_interval")
        for key in POLICIES:
            s = result[mode]["policies"][key]
            print(key, s["rounds"], s["admitted"], s["accepted"], s["tails"],
                  round(s["gain_pct"], 3), [round(x, 3) for x in s["ci95_pct"]])
        print("clairvoyant minimum iterations:", result[mode]["oracle"]["min_iterations"])


if __name__ == "__main__":
    main()
