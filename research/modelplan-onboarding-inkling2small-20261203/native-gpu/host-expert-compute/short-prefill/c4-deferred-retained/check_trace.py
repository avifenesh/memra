"""Check four-user request encoding and GPU time accounting without a new model load."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def verify(short, bench, base, shard, archive, output):
    assets = Path(__file__).resolve().parent
    sys.path[:0] = [str(shard), str(assets / "cupti"), str(assets)]
    import check_protocol as fixture

    def extension(here, dest, common, pipe, sched, step, old, panel, heads, ready, result_path):
        from serving_helpers import read, save
        Admission = fixture.load("visit_serving", assets / "visit_serving.py").Admission
        import transfer_trace as trace

        protocol = read(base / "armed.json")
        lookup = {m["case"]: m for m in panel}
        members = [lookup[key] for key in protocol["cases"]]
        slots = (1, 2, 3, 0)
        ids = {m["case"]: [index] * 64 for index, m in enumerate(members)}
        order = list(zip(slots, members, strict=True))
        recorded = [dict(positions=[[s, len(m["tokens"]) + i] for s, m in (order if i % 2 == 0 else order[::-1])])
                    for i in range(63)]
        options = old.Options(pipe, 64, "overlap_gather", True, 0)
        clients = {arm: Admission(options, "visit_retained_wave", segmented_uploads=False, decode_transfer=mode)
                   for arm, mode in (("immediate", "overlap_gather"), ("deferred", "overlap_gather_deferred_retained"))}
        starts, markers, modes = [], [], []
        write = pipe.write
        def wire(raw):
            req = json.loads(raw)
            if req.get("memory_state"):
                assert len(modes) in (36, 72) and len(req) == 1
                pipe.reply = dict(event="memory_state", borrowed_decode_bytes=3072, decode_cache_bytes=4096)
                return
            write(raw)
            if "decode_sessions" in req:
                modes.append(req["expert_wave_transfer"])
                assert req["expert_schedule"] == "visit_retained_wave" and not req["segmented_uploads"]
                pipe.reply["counters"]["router_host_round_trips"] = 48
                pipe.reply["counters"]["deferred_retained_bytes"] = 1024 if modes[-1].endswith("deferred_retained") else 0
        def activate(proc, folder):
            assert proc is pipe and folder == dest
            starts.append(len(modes))
        clocks = []
        def mark(proc, path, number, decode):
            markers.append(number)
            start = number * 1000
            clocks.append((start, start + 850))
            return decode(), {"start_ns": start, "end_ns": start + 850}

        pipe.clears = 0
        with patch.object(pipe, "write", wire):
            windows = trace.capture(pipe, dest, sched, clients, members, ids, recorded, activate, mark)
        assert starts == [33] and markers == list(range(1, 7)) and pipe.clears == 2
        assert modes == ["overlap_gather"] * 36 + ["overlap_gather_deferred_retained"] * 36
        assert [w["marker"] for w in windows if "native_memory_after_grant" in w] == [3, 6]
        host = dest / "host.tsv"
        host.write_text("".join(f"{i}\tmain\tcuLaunchKernel\t2\t10\t5\t0\n" for i in markers) + "# end\n")
        device = dest / "activity.tsv"
        events = []
        for row, (start, end) in zip(windows, clocks, strict=True):
            # Equal physical transfers. The second arm's kernel covers more of the copy.
            kernel = start + (250 if row["arm"] == "immediate" else 175)
            events.extend([f"{start+50}\t{start+200}\t0\t2\t1\t1024\tpageable\tmemcpy",
                           f"{start+200}\t{start+350}\t0\t4\t1\t3072\tpinned\tmemcpy",
                           f"{kernel}\t{start+650}\t0\t3\t0\t0\tcompute",
                           f"{start+680}\t{end-20}\t0\t2\t2\t16\tmemcpy"])
        device.write_text("\n".join(events + ["# end\tdropped=0\tmalformed=0", ""]))
        split = trace.report(dest, windows)
        assert all(abs(p["overlap_change_ms"] - .000075) < 1e-12 for p in split["pairs"])
        assert all(p["matched_expert_bytes"] and p["matched_gather_bytes"] for p in split["pairs"])
        for row in split["steps"]:
            assert [(g["stream"],g["source"],g["bytes"]) for g in row["h2d_by_stream_and_source"]] == [
                (2,"pageable",1024), (4,"pinned",3072)]
            assert abs(sum(g["with_kernels_ms"] for g in row["h2d_by_stream_and_source"]) - row["overlap_ms"]) < 1e-12
        corrupted = [dict(w) for w in windows]
        corrupted[-1]["output"] = [-1] * 4
        try:
            trace.report(dest, corrupted)
        except AssertionError:
            pass
        else:
            raise AssertionError("unmatched outputs accepted")
        clean = device.read_text()
        device.write_text("999\t1010\t0\t4\t1\t4096\tpinned\tmemcpy\n" + clean)
        try:
            trace.report(dest, windows)
        except AssertionError:
            pass
        else:
            raise AssertionError("activity crossing a grant boundary accepted")
        device.write_text(clean.replace("dropped=0", "dropped=1"))
        try:
            trace.report(dest, windows)
        except AssertionError:
            pass
        else:
            raise AssertionError("incomplete device trace accepted")
        # Independently compare the device parser with the published, single-stream RTX step.
        captured = archive / "partial-decode"
        prior = read(archive / "partial-decode.json")
        raw = (captured / "activity.tsv").read_text().splitlines()[:-1]
        bounds = [(int(r.split("\t", 2)[0]), int(r.split("\t", 2)[1])) for r in raw]
        full = trace.analyze(captured, [dict(start_ns=min(x for x, _ in bounds),
            end_ns=max(y for _, y in bounds), counters={"expert_upload_bytes": prior["h2d_bytes"]})])
        measured = full["steps"][0]
        assert full["activity_sha256"] == prior["activity_sha256"]
        assert all(g["source"] == "unrecorded" for g in measured["h2d_by_stream_and_source"])
        for new, original in (("wall_ms", "device_interval_ms"), ("idle_ms", "gpu_idle_ms"),
                              ("kernel_ms", "kernel_ms"), ("h2d_ms", "h2d_ms"), ("h2d_bytes", "h2d_bytes")):
            assert abs(measured[new] - prior[original]) < 1e-7
        env_key = "MEMRA_CUPTI_TRACE"
        previous = os.environ.get(env_key)
        @contextmanager
        def load():
            assert os.environ[env_key] == "capture"
            yield pipe
            assert os.environ.get(env_key) == previous
        with trace.loaded(load(), {env_key: "capture"}) as native:
            assert native is pipe and os.environ.get(env_key) == previous
        # The router crossover replays the same physical slot order using the
        # Q8/Q5 admission wrapper. Only the sixth projection rule changes.
        ProjectionAdmission = fixture.load("projection_wire", assets.parent / "kv-c4-k8v5/visit_serving.py").Admission
        shapes = assets.parent / "c4-q5-fold-projections"
        rules = read(shapes / "projection-plan.json")["rules"]
        router = read(shapes / "shape-coverage.json")["next_router_rule"]
        shape_arms = ("five_shapes", "six_shapes")
        candidates = {a: ProjectionAdmission(options, "visit_retained_wave", segmented_uploads=False,
                                             projection_rules=r) for a,r in zip(shape_arms,(rules,rules+[router]),strict=True)}
        shape_counts, shape_markers, shape_starts = [], [], []
        def projection_wire(raw):
            req = json.loads(raw)
            if req.get("memory_state"):
                assert len(shape_counts) in (36, 72, 108)
                pipe.reply = dict(event="memory_state", borrowed_decode_bytes=3072, decode_cache_bytes=4096)
                return
            write(raw)
            if "decode_sessions" in req:
                requested = req.get("small_bf16_projections", [])
                count = len(requested)
                assert req["expert_schedule"] == "visit_retained_wave" and not req["segmented_uploads"]
                assert ([4,4608,384,"shared_weights"] in requested) == (count == 6)
                shape_counts.append(count)
                pipe.reply["counters"].update(router_host_round_trips=48,small_bf16_projections=48*(count+2) if count else 0,
                                              grouped_bf16_launches=48 if count else 0)
        def shape_mark(proc, path, number, call):
            shape_markers.append(number)
            return call(), dict(start_ns=number*1000,end_ns=number*1000+850)
        pipe.clears = 0
        with patch.object(pipe, "write", projection_wire):
            projected = trace.capture(pipe, dest, sched, candidates, members, ids, recorded,
                                      lambda *args: shape_starts.append(len(shape_counts)), shape_mark, arms=shape_arms)
        assert shape_counts == [5]*36+[6]*36 and shape_starts == [33] and pipe.clears == 2
        assert shape_markers == list(range(1,7))
        assert [(w["arm"],w["position"]) for w in projected] == [(a,p) for a in shape_arms for p in trace.POSITIONS]
        assert all(projected[i][k] == projected[i+3][k] for i in range(3) for k in ("input","output","starting_positions"))
        three_arms = ("default", *shape_arms)
        candidates["default"] = ProjectionAdmission(options, "visit_retained_wave", segmented_uploads=False)
        shape_counts.clear()
        shape_markers.clear()
        shape_starts.clear()
        pipe.clears = 0
        with patch.object(pipe, "write", projection_wire):
            try:
                trace.capture(pipe, dest, sched, candidates, members, ids, recorded, arms=three_arms)
            except AssertionError:
                assert pipe.clears == 0 and not shape_counts
            else:
                raise AssertionError("accepted more than eight native marker windows")
            sampled = trace.capture(pipe, dest, sched, candidates, members, ids, recorded,
                                    lambda *args: shape_starts.append(len(shape_counts)), shape_mark,
                                    arms=three_arms, positions=(34,36))
        assert shape_counts == [0]*36+[5]*36+[6]*36 and shape_starts == [33] and pipe.clears == 3
        assert shape_markers == list(range(1,7))
        assert [(w["arm"],w["position"]) for w in sampled] == [(a,p) for a in three_arms for p in (34,36)]
        assert all(sampled[i][k] == sampled[i+2][k] == sampled[i+4][k] for i in (0,1)
                   for k in ("input","output","starting_positions"))
        save(result_path, dict(scope="Linux CPU wire replay, synthetic intersecting streams and archived sponsored C8 trace",
             four_user_decode_grants=len(modes), cold_resets=len(clients), trace_activation_after_grants=starts[0],
             projection_replay_grants=len(shape_arms)*36, projection_markers=[w["marker"] for w in projected], exact_router_rule_on_second_arm=True,
             three_arm_replay_grants=len(shape_counts), three_arm_markers=shape_markers, native_window_limit_checked=True,
             markers=markers, matched_positions=trace.POSITIONS, recorded_slot_order_verified=True, mismatched_outputs_rejected=True,
             dropped_activity_rejected=True, partial_grant_activity_rejected=True,
             stream_and_memory_kind_overlap_verified=True, isolated_launch_environment=True,
             archived_activity_sha256=full["activity_sha256"], archived_h2d_bytes=measured["h2d_bytes"],
             archived_ms={k:measured[k] for k in ("wall_ms","kernel_ms","h2d_ms","overlap_ms","idle_ms")},
             method_sha256=hashlib.sha256((assets/"transfer_trace.py").read_bytes()).hexdigest()))

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
