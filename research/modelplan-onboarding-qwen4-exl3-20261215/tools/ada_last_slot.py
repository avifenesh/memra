"""Counterfactual changes to only the final admitted Tether proposal on eight frozen paths."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from typing import NamedTuple

import ada_prefix_policy as base
from ada_graph_admission import require


ROOT = base.ROOT / "ada-selector"
POLICIES = ("q35", "one", "all", "later", "low", "vote", "overlap", "oracle")


def proposal(record, n, rule, votes, prior_id, protect_tail):
    """At decision time only the proposed path, its scores and past tokens are available."""
    require(rule in POLICIES and 1 <= n <= 4 and len(record["q"]) >= n, "policy or width")
    scores = base.survival(record["q"][:n])
    k = base.prefix(scores, .35)
    proposed = tuple(record["path"][:k])
    ids = record["candidates"][16 * (k - 1):16 * k]
    require(len(proposed) == k and len(ids) == len(set(ids)) == 16 and proposed[-1] in ids, "candidate set")
    if protect_tail and n < 4:
        return proposed
    swap = (rule == "all" or (rule == "one" and k == 1) or (rule == "later" and k > 1)
            or (rule == "low" and k == 1 and scores[0] < base.f32(.35)) or (rule == "vote" and k in votes))
    if swap:
        return (*proposed[:-1], ids[0])
    if rule == "overlap" and k == 1 and prior_id in ids:
        return (prior_id,)
    return proposed


class Event(NamedTuple):
    pos: int
    width: int
    reached: bool
    disagreement: bool
    head_hit: bool
    selector_hit: bool
    changed: bool
    outcome: str | None


def overlap(record, step, committed):
    """A prior raw prediction is eligible only after an entirely matched earlier prefix."""
    advance = step.end - step.pos
    require(len(committed) == advance, "committed prefix")
    if advance >= step.proposed or list(committed) != record["path"][:advance]:
        return None
    return record["candidates"][16 * advance]


def walk(row, rule, votes=(), protect_tail=False):
    tokens = row["tokens"]
    steps, events, prior = [], [], None
    pos = 1
    while pos < len(tokens) - 1:
        n = min(4, len(tokens) - pos - 1)
        record = row["inspection"][pos - 1]
        ids = proposal(record, n, rule, votes, prior, protect_tail)
        k = len(ids)
        # Only the oracle sees the last slot's truth before selecting.
        truth = tokens[pos:pos + k]
        head = record["candidates"][16 * (k - 1)]
        original = tuple(record["path"][:k])
        require(ids[:-1] == original[:-1], "changed conditioning")
        if rule == "oracle" and not (protect_tail and n < 4) and head == truth[-1]:
            ids = (*ids[:-1], head)
        accepted = next((j for j in range(k) if ids[j] != truth[j]), k)
        step = base.Step(pos, n, k, accepted)
        steps.append(step)
        reached = tuple(truth[:-1]) == original[:-1]
        actual = "rescue" if ids[-1] == truth[-1] else "loss" if original[-1] == truth[-1] else "both_wrong"
        changed = ids[-1] != original[-1]
        events.append(Event(pos, k, reached, head != original[-1], head == truth[-1],
                            original[-1] == truth[-1], changed, actual if changed and reached else None))
        prior = overlap(record, step, tokens[pos:step.end])
        pos = step.end
    if pos == len(tokens) - 1:
        steps.append(base.Step(pos, 0, 0, 0))
    require(steps[-1].end == len(tokens), "wrong end")
    return steps, events


def disagreements(events):
    """Count only decisions that could actually change the accepted prefix."""
    totals = {k: Counter() for k in range(1, 5)}
    for e in events:
        if e.reached and e.disagreement:
            totals[e.width].update(n=1, head=e.head_hit, selected=e.selector_hit,
                                   neither=not (e.head_hit or e.selector_hit))
    return totals


def fit(inputs, held_out):
    # Frozen q35 starts, one vote from each reached disagreement.
    totals = {k: Counter() for k in range(1, 5)}
    for key, events in inputs.items():
        if key != held_out:
            for k, count in disagreements(events).items():
                totals[k].update(count)
    return tuple(k for k, count in totals.items() if count["head"] > count["selected"])


def score(rows, frozen, params, prices, rule, protect_tail):
    totals, per_prompt = Counter(), {}
    durations = {m: {} for m in prices}
    for name, row in rows.items():
        steps, events = walk(row, rule, params[name], protect_tail)
        reference = {e.pos for e in frozen[name]}
        reached = Counter(e.outcome for e in events if e.outcome)
        shared = Counter(e.outcome for e in events if e.outcome and e.pos in reference)
        metrics = dict(rounds=len(events), tails=len(steps) - len(events), admitted=sum(s.kept for s in steps),
                       computed=sum(s.proposed for s in steps), accepted=sum(s.accepted for s in steps),
                       changed=sum(e.changed for e in events), new_starts=sum(e.pos not in reference for e in events),
                       rescue=reached["rescue"], loss=reached["loss"], neither=reached["both_wrong"],
                       same_start_rescue=shared["rescue"], same_start_loss=shared["loss"])
        require(len(steps) + metrics["accepted"] == len(row["tokens"]) - 1, "output count")
        totals.update(metrics)
        widths = "".join(str(s.kept) for s in steps)
        costs = {}
        for mode, table in prices.items():
            costs[mode] = durations[mode][name] = base.price(steps, table)
        per_prompt[name] = dict(**metrics, widths=widths, ms=costs,
                                changes=[[e.pos, e.width, e.outcome] for e in events if e.changed])
    return dict(**totals, prompts=per_prompt), durations


def run():
    prior = base.ROOT / "ada-policy/summary.json"
    require(base.digest(prior) == "13c7c7ed58474f1e259b1dd93cf04b912b4a6f8876dccd7f84c89315a72aaea7"
            and base.digest(Path(base.__file__)) == "1ce825d44b85a392f192b52e33d467622dc892499e0b314f98049c16cfca6718",
            "wrong prefix study")
    recorded = json.loads(prior.read_bytes())
    file, used = base.bind()
    probes, groups, _ = base.load(file)
    rows = {p["name"][:-2]: p for p in probes}
    require(len(rows) == 8 and all(h == recorded["inputs"][k] for k, h in used.items()), "control identity")
    prices, noise = {}, {}
    for mode in ("eager", "graph"):
        prices[mode], cells = base.cost_model(groups["tether", "suite", mode])
        require(base.verifier.close(cells, recorded[mode]["prices"]), "cost table")
        noise[mode] = statistics.median(abs(x) for x in recorded[mode]["control_error_pct"].values())
    frozen = {}
    for name, row in rows.items():
        steps, frozen[name] = walk(row, "q35")
        for mode in prices:
            for group in groups["tether", "speed", mode]:
                for suffix in ("-0", "-1"):
                    base.audit(steps, group[name + suffix])
            check = recorded[mode]["policies"]["q35"]["prompts"][name + "-"]
            require(base.verifier.close(check, base.summarize(steps, prices[mode])), "different control")
    votes = {name: fit(frozen, name) for name in rows}
    summary = dict(parent=base.digest(prior), inputs=used, median_abs_control_error_pct=noise, votes=votes,
                   reached={str(k): dict(v) for k, v in disagreements(e for ev in frozen.values() for e in ev).items()})
    panels = {}
    for label, protect in (("all_blocks", False), ("full_blocks_only", True)):
        panels[label] = {}
        for rule in POLICIES:
            stats, durations = score(rows, frozen, votes, prices, rule, protect)
            if rule == "q35":
                reference = durations
            stats["relative"] = {m: base.contrast(reference[m], times) for m, times in durations.items()}
            panels[label][rule] = stats
    summary["panels"] = panels
    summary["advance"] = [rule for rule in POLICIES if rule not in ("q35", "oracle") and all(
        stat["ci95_pct"][0] > 0 and stat["gain_pct"] > noise[m]
        for panel in panels.values() for m, stat in panel[rule]["relative"].items())]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="write a new result instead of checking the frozen replay")
    args = parser.parse_args()
    raw = json.dumps(run(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    result = json.loads(raw)
    if args.record:
        with args.record.open("x") as out:
            out.write(raw)
    else:
        require(base.verifier.close(result, json.loads((ROOT / "summary.json").read_bytes())), "different replay")
    print("Reached disagreements:", result["reached"])
    print("Held-out votes:", result["votes"])
    for label, panel in result["panels"].items():
        print(label, "rounds tails admitted accepted rescues losses changed_starts estimated_pct [prompt interval]")
        for tag in POLICIES:
            s = panel[tag]
            print(tag, *(s[k] for k in ("rounds", "tails", "admitted", "accepted", "rescue", "loss", "new_starts")),
                  *(f"{m} {x['gain_pct']:+.3f} [{x['ci95_pct'][0]:+.3f},{x['ci95_pct'][1]:+.3f}]"
                    for m, x in s["relative"].items()))
    print("Advance to independent testing:", result["advance"])
