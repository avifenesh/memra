"""Matched client bursts on one checkpoint, GPU-owned expert path and native build."""

import json
from pathlib import Path
from statistics import median
import tempfile
import time
import heldout_http
from quality_helpers import quality, differences
from serving_helpers import read, save, sha


class Admission:
    def __init__(self, client, mode, *, segmented_uploads=None, projection_rules=()):
        self.client = client
        self.mode = mode
        self.segmented_uploads = segmented_uploads
        self.projections = {}
        for rule in projection_rules:
            width = rule["rows"]
            self.projections.setdefault(width, []).append([width, rule["inputs"], rule["outputs"], rule["method"]])
        self.proc = client.proc
        self.pid = self.proc.pid
        self.stdout = self.proc.stdout
        self.stdin = self

    def write(self, line):
        req = json.loads(line)
        if req.get("decode_sessions"):
            req.update(expert_schedule=self.mode, expert_wave_transfer="overlap_gather")
            rules = self.projections.get(len(req["decode_sessions"]))
            if rules:
                req["small_bf16_projections"] = rules
        single_decode = req.get("append") and req.get("max_tokens") == 1 and len(req.get("tokens", ())) == 1
        if self.segmented_uploads is not None and (req.get("decode_sessions") or single_decode):
            req["segmented_uploads"] = self.segmented_uploads
        return self.client.stdin.write(json.dumps(req) + "\n")

    def flush(self):
        self.client.stdin.flush()


def summarize(row, members, *, output_tokens=34, prefix_tokens=12):
    assert 1 <= prefix_tokens < output_tokens
    first, last = prefix_tokens - 1, output_tokens - 1
    steps = output_tokens - prefix_tokens
    lens = {row["users"][m["case"]]["slot"]: len(m["tokens"]) for m in members}
    samples = [
        d
        for grant, d in zip(row["decode_grants"], row["decode_steps"], strict=True)
        if len(grant) == len(members) and all(pos - lens[s] >= first for s, pos in grant)
    ]
    users = list(row["users"].values())
    assert len(users) == len(members) and all(len(u["ids"]) == output_tokens for u in users)
    start = min(u["sent_s"] + u["client_arrivals_s"][first] for u in users)
    end = max(u["sent_s"] + u["client_arrivals_s"][last] for u in users)
    result = {
        "full_width_continuation_steps": len(samples),
        "median_native_step_ms": median(s["native_roundtrip_ms"] for s in samples)
        if samples
        else None,
        "continuation_aggregate_tok_s": steps * len(users) / (end - start),
        "continuation_median_tok_s_user": median(
            steps / (u["client_arrivals_s"][last] - u["client_arrivals_s"][first])
            for u in users
        ),
        "late_ranked_layers": sum(s["ranked_visit_layers"] for s in samples),
        "late_expert_upload_bytes": sum(
            s["counts"].get("expert_upload_bytes", 0) for s in samples
        ),
        "ttft_p50_s": row["ttft_p50_s"],
        "ttft_p95_s": row["ttft_p95_s"],
        "end_to_end_aggregate_tok_s": row["aggregate_tok_s"],
        "matched_ids": row["all_ids_match_control"],
        "peak_clients": row["client_peak_inflight"],
    }
    if row.get("gather_fields"):
        # Native counters are conditional. Keep an absent counter distinguishable from a measured zero.
        result["continuation_native_gather"] = {
            key: {"sum": sum(values), "reported_grants": len(values)}
            for key in row["gather_fields"]
            if (values := [step["counts"][key] for step in samples if key in step["counts"]])
        }
    return result


def run(here, out, base, engine, cfg, q, m, plan, prices, sched, step, old, members):
    release = read(here / "visit-release.json")
    assert sha(here / "visit-retention.native") == release["binary_sha256"]
    width = sum(len(v["tokens"]) for v in members)
    contexts = [max(v["context"], len(v["tokens"]) + 34) for v in members]
    extended = [dict(v, context=n) for v, n in zip(members, contexts, strict=True)]
    assert len(members) == 8 and width == 3023 and max(contexts) == 262144
    width_receipt = out / "device-grant-serving.json"
    if width_receipt.is_file() and read(width_receipt).get("phase") == "complete":
        from device_grant_serving import decode_width

        grant_width, _ = decode_width(read(width_receipt))
    else:
        grant_width = 2304
    grants = read(here / "grant-width-schedules.json")["schedules"][
        f"{grant_width}-fair"
    ]
    archive = read(here / "gather-quality.json")
    prior = {v["case"]: archive["cases"][v["case"]]["gather"]["ids"] for v in members}
    common = {
        **base,
        "native_commit": release["native_commit"],
        "binary_sha256": release["binary_sha256"],
        "session_contexts": contexts,
        "logical_prompt_width": grant_width,
        "placement": "stock permanent expert layout",
        "decode_host_ranks": 0,
        "phase": "running",
        "rounds": [],
    }
    dest = out / f"visit-model-{time.time_ns()}"
    dest.mkdir()
    previous = engine.HERE
    try:
        with tempfile.TemporaryDirectory(prefix="memra-native-visits-") as temp:
            engine.HERE = Path(temp)
            (engine.HERE / "inkling2-exl3").write_bytes(
                (here / "inkling2-exl3").read_bytes()
            )
            (engine.HERE / "inkling2-exl3").chmod(0o755)
            (engine.HERE / "sharding-launcher").symlink_to(here / "visit-launcher")
            with engine.model(
                cfg, q, m, plan, prices[str(width)], dest, width, 128, contexts, False
            ) as proc:
                assert (
                    sha(Path("/proc") / str(proc.pid) / "exe")
                    == release["binary_sha256"]
                )
                ready = read(dest / "ready.json")["ready"]
                assert ready["session_contexts"] == contexts and ready["chunk"] == width
                clients = {
                    name: Admission(
                        old.Options(proc, 64, "overlap_gather", True, 0), name
                    )
                    for name in ("retained_wave", "visit_retained_wave")
                }

                def burst(name, tag, ids):
                    directory = out / f"visit-retention-{tag}-{name}"
                    row = heldout_http.run(
                        here,
                        directory,
                        {**common, "mode": name},
                        sched,
                        clients[name],
                        step,
                        extended,
                        ids,
                        grant_width,
                        first_window_ms=3,
                        output_tokens=34,
                        coalesce_new_decoders=True,
                        profile_decode=True,
                    )
                    for line in (directory / "turns.jsonl").read_text().splitlines():
                        entry = json.loads(line)
                        if "session" in entry:
                            row["users"][entry["session"]]["sent_s"] = entry["sent"]
                    return row

                warm = burst("retained_wave", "warm", prior)
                ids = {k: v["ids"] for k, v in warm["users"].items()}
                common["prior_12_ids_match"] = all(
                    ids[k][: len(v)] == v for k, v in prior.items()
                )
                positions = (1, 2, 6, 12, 24, 34)
                reference = quality(
                    clients["retained_wave"],
                    sched,
                    extended,
                    grants,
                    ids,
                    positions=positions,
                )[0]
                candidate = quality(
                    clients["visit_retained_wave"],
                    sched,
                    extended,
                    grants,
                    ids,
                    positions=positions,
                )[0]
                heads = differences(reference, candidate)
                common["heads"] = heads
                common["exact_heads"] = sum(v["fp32_exact"] for v in heads.values())
                assert len(heads) == 48
                save(out / "visit-retention-serving.json", common)
                for i, names in enumerate((list(clients), list(reversed(clients)))):
                    observations = {}
                    for name in names:
                        row = burst(name, str(i), ids)
                        observations[name] = summarize(row, extended)
                    common["rounds"].append(observations)
                    save(out / "visit-retention-serving.json", common)
                treated = "visit_retained_wave"
                control = "retained_wave"
                ratios = [
                    r[treated]["continuation_aggregate_tok_s"]
                    / r[control]["continuation_aggregate_tok_s"]
                    for r in common["rounds"]
                ]
                parity = (
                    common["prior_12_ids_match"]
                    and common["exact_heads"] == 48
                    and all(
                        a["matched_ids"]
                        and a["peak_clients"] == 8
                        and a["full_width_continuation_steps"] == 22
                        for r in common["rounds"]
                        for a in r.values()
                    )
                )
                common.update(
                    phase="complete",
                    quality_and_width_passed=parity,
                    paired_continuation_rate_ratios=ratios,
                    ranked_admission_exercised=all(
                        r[treated]["late_ranked_layers"] > 0
                        and r[control]["late_ranked_layers"] == 0
                        for r in common["rounds"]
                    ),
                    serving_win=parity
                    and min(ratios) > 1
                    and all(
                        r[treated]["late_ranked_layers"] > 0
                        and r[control]["late_ranked_layers"] == 0
                        for r in common["rounds"]
                    ),
                )
                save(out / "visit-retention-serving.json", common)
    finally:
        engine.HERE = previous
