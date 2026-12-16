"""Read a single-request Nsight SQLite export. Timings include profiler overhead."""
import argparse
from collections import Counter, namedtuple
import json
from pathlib import Path
import sqlite3
from statistics import mean, median


Kernel = namedtuple("Kernel", "start end name gx gy")


def spans(kernels, tether):
    """Pair the 40-layer target with each draft. Exclude prefill and short tails."""
    previous = 0
    for i, k in enumerate(kernels):
        if k.name != "exl3_head_rows" or kernels[i+2].name != "argmax_partial_f32":
            continue
        width = kernels[i+1].gy
        end = i + 2 + width * 2
        assert kernels[i+1].name == "rotate" and kernels[i+1].gx == 1940
        assert all(x.name == "argmax_final_f32" for x in kernels[i+3:end:2])
        if width == 4:
            # A fresh target always runs all 40 routed layers. Replay and
            # the MTP draft block must be outside the verify span.
            banks = [j for j in range(previous, i) if kernels[j].name == "exl3_bank_ilp"]
            assert len(banks) >= 120
            first = banks[-120]
            stages = [j for j in range(previous, first)
                      if kernels[j].name == "hc_diet_stage0_mt_f32" and kernels[j].gy == 4]
            assert len(stages) >= 2
            verify = stages[-2]
            assert sum(x.name == "hc_diet_stage0_mt_f32" for x in kernels[verify:i]) == 81
            if tether:
                slots, = [j for j in range(previous, verify) if kernels[j].name == "tether_slots_f32"]
                start = slots - 7
                assert kernels[start].name.startswith("rms_norm") and kernels[start+1].name == "mul_f32"
                assert kernels[verify-1].gx == 256 and kernels[verify-1].name.startswith("qmatvec")
                assert kernels[verify-2].name.startswith("topk_rows_")
                yield "tether", start, verify
            elif previous:
                # Includes any MTP catch-up and rewind since the previous
                # verify. Skip the first interval (prefill and warm-up).
                yield "mtp_between", previous, verify
            yield "verify", verify, end
        previous = end


def component(k):
    if k.name in ("exl3_head_rows", "product") and k.gx == 15520:
        return "packed_head"
    if k.name.startswith("topk_rows_"):
        return "topk"
    if k.name.startswith("qmatvec"):
        return "dense"
    if k.name.startswith("hc_diet"):
        return "hc"
    if k.name.startswith("exl3_bank"):
        return "experts"
    if "gdn" in k.name:
        return "gdn"
    if "sdpa" in k.name:
        return "attention"
    return "other"


def rewind_intervals(kernels, copies, verifies, row):
    """Count just the GDN state restores between consecutive full K3 blocks.

    A prefix reject copies 32 x 128 x 128 FP32 values in each of 30 layers.
    The end of the request can lack a bonus, so exclude the last block and
    any interval followed by a short verification. No cutoff/adaptive runs.
    """
    spec = row["spec"]
    assert row["stop"] is None and len(row["tokens"]) == row["processed"]
    assert not spec["adaptive"] and not spec["cutoff"] and not spec.get("fixed_cost")
    ends = [1] + [end for end, _ in spec["round_wall_ms"]]
    assert ends[-1] == row["processed"] and len(ends) == 1 + spec["rounds"] + spec["plain_steps"]
    if spec.get("block_widths"):
        widths = spec["block_widths"]
        assert len(widths) == spec["rounds"]
        assert widths[:len(verifies)] == [[3, 3]] * len(verifies)
        assert all(a == b < 3 for a, b in widths[len(verifies):])
    else:
        assert spec["drafted"] == 3 * spec["rounds"] and len(verifies) == spec["rounds"]
    events = [(a, b) for a, b, kind, size in copies if kind == 8 and size == 32 * 128 * 128 * 4]
    groups = {"reject": [], "full": []}
    for i, ((_, prev_end), (next_start, _)) in enumerate(zip(verifies, verifies[1:])):
        start, end = kernels[prev_end-1].end, kernels[next_start].start
        kept = ends[i+1] - ends[i]
        assert 1 <= kept <= 4 and end > start
        restores = [(a, b) for a, b in events if start <= a < end]
        assert len(restores) == (30 if kept < 4 else 0), (i, kept, len(restores))
        assert all(a <= b <= end for a, b in restores)
        groups["full" if kept == 4 else "reject"].append(
            (end-start, len(restores), sum(b-a for a, b in restores)))
    for kind, group in groups.items():
        if group:
            gaps, counts, durations = zip(*group)
            print("inter_verify", kind, len(group), "mean_gap_us", round(mean(gaps)/1e3, 3),
                  "gdn_copies_per_gap", counts[0], "mean_copy_sum_us", round(mean(durations)/1e3, 3))


def analyze(path, receipt):
    cfg, *requests = [json.loads(s) for s in receipt.read_text().splitlines() if s.startswith("{")]
    assert cfg["depth"] == 3 and cfg["drafter"] in ("tether-v4", "mtp")
    assert requests and all(r["tokens"] == requests[-1]["tokens"] for r in requests)
    spec = requests[-1]["spec"]
    tether = cfg["drafter"] == "tether-v4"
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        kernels = [Kernel(*r) for r in db.execute(
            "select k.start,k.end,s.value,k.gridX,k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on k.shortName=s.id order by k.start")]
        copies = list(db.execute("select start,end,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start"))
    totals, handoff, verifies = {}, [], []
    for name, start, end in spans(kernels, tether):
        row = Counter()
        # CUPTI can report slightly overlapping intervals on one stream.
        # Compute idle gaps against the union, not the summed durations.
        cursor = kernels[start].start
        for k in kernels[start:end]:
            row[component(k)] += k.end - k.start
            row["between_kernels"] += max(0, k.start - cursor)
            cursor = max(cursor, k.end)
        row["kernel_sum"] = sum(row.values()) - row["between_kernels"]
        row["kernel_span"] = cursor - kernels[start].start
        row["kernel_union"] = row["kernel_span"] - row["between_kernels"]
        if name == "verify":
            verifies.append((start, end))
        if name == "tether":
            begin, finish = kernels[end-1].end, kernels[end].start
            block = [(a,b,kind,size) for a,b,kind,size in copies if begin <= a < finish]
            assert [size for _,_,kind,size in block if kind == 2] == [192,192,3072]
            # Includes host work and scheduling. It is not pure selector time.
            handoff.append(finish-begin)
        totals.setdefault(name, []).append(row)
    count = len(totals["verify"])
    assert 0 < count <= spec["rounds"] and spec["rounds"] - count <= 3
    if tether and "block_widths" in spec:
        assert count == spec["block_widths"].count([3,3])
    print(cfg["drafter"], "full K3", count, "of", spec["rounds"], "rounds")
    for name, rows in totals.items():
        print(name, len(rows), "mean_us", json.dumps(
            {key:round(sum(r[key] for r in rows)/len(rows)/1e3, 3)
             for key in sorted(set().union(*rows))}))
    if handoff:
        print("selector_to_verify_gap_median_us", round(median(handoff)/1e3, 3))
    rewind_intervals(kernels, copies, verifies, requests[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    analyze(args.sqlite, args.receipt)
