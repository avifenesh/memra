"""Run the pinned Layby HTTP/SSE replay against Memra with the four selected prompts."""

import asyncio
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
import time


BRIDGE_SHA = "a34e017a572711ac40c1d16a58ae4977259b378ccffa65e1cd79d6a4c117d3fe"
DRIVER_SHA = "a95e417925e6c4a0b1b5f64bab0b0f4d45d4f054013bdf97ff5be6444e3ba80c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(text, before, after):
    assert text.count(before) == 1, before
    return text.replace(before, after)


def prepare(bridge, driver, dest):
    assert sha(bridge) == BRIDGE_SHA and sha(driver) == DRIVER_SHA
    text = driver.read_text()
    text = replace(text, '    st["history"] = st["history"] + toks(st["rng"], t["new_tokens"])',
        '''    if "input_ids" in t:
        tokens = t["input_ids"]
        if len(tokens) != t["new_tokens"] or any(type(v) is not int or not 0 <= v < a.vocab for v in tokens):
            raise ValueError("invalid explicit input tokens")
        t = dict(t, replay_session=s["id"])
    else:
        tokens = toks(st["rng"], t["new_tokens"])
    st["history"] = st["history"] + tokens''')
    text = replace(text, '    if hint != "none":\n        body["vllm_xargs"]',
        '    if "replay_session" in t:\n        body["user"] = t["replay_session"]\n    if hint != "none":\n        body["vllm_xargs"]')
    text = replace(text, '    ttft, out_ids, usage = None, [], None',
        '    ttft, out_ids, usage = None, [], None\n    start = time.perf_counter()\n    arrivals = []')
    text = replace(text, '                if ids and ttft is None:\n                    ttft = time.time() - t0',
        '''                if ids:
                    received = time.perf_counter() - start
                    arrivals.extend([received] * len(ids))
                    if ttft is None:
                        ttft = received''')
    text = replace(text, 'return out_ids, dict(ttft=ttft, e2e=t1 - t0, sent=t0 - t_zero, usage=usage)\n\n\ndef merge_ids',
        'return out_ids, dict(ttft=ttft, e2e=t1 - t0, sent=t0 - t_zero, usage=usage,\n'
        '                         client_arrivals_s=arrivals, client_output_ids=out_ids)\n\n\ndef merge_ids')
    client = dest / "heldout_layby_replay.py"
    client.write_text(text)
    text = replace(bridge.read_text(), "HERE / 'layby_replay.py'", "HERE / 'heldout_layby_replay.py'")
    text = replace(text, DRIVER_SHA, sha(client))
    text = replace(text, "            turns = [[rng.randrange(1000, vocab) for _ in range(t['new_tokens'])] for t in user['turns']]\n            key = tuple(turns[0][:8])",
        """            turns = [t['input_ids'] if 'input_ids' in t else [rng.randrange(1000, vocab)
                     for _ in range(t['new_tokens'])] for t in user['turns']]
            key = user['id'] if 'input_ids' in user['turns'][0] else tuple(turns[0][:8])""")
    text = replace(text, "user = users.users[tuple(prompt[:8])]", "user = users.users[payload.get('user', tuple(prompt[:8]))]")
    text = replace(text, "        ttft, queue = [r['ttft']", "        if not rr:\n            continue\n        ttft, queue = [r['ttft']")
    (dest / "heldout_layby_bridge.py").write_text(text)


def run(here, out, context, scheduler, client, step, members, control_ids, width, *,
        whole=False, solo=False, first_window_ms=0, extension_ms=0, output_tokens=12,
        coalesce_new_decoders=False, profile_decode=False, observe_prompt=None, solo_case=None):
    from overlap_trial import timing_scheduler
    from registered_serving import COUNTERS
    from serving_helpers import read, save
    import numpy as np
    routes = read(here / "routes.json")["members"]
    expected = {r["case"]: r["token_sha256"] for r in routes}
    assert [m["case"] for m in members] == read(here / "armed.json")["cases"]
    for member in members:
        assert hashlib.sha256(np.asarray(member["tokens"], dtype="<u4").tobytes()).hexdigest() == expected[member["case"]]
    assert first_window_ms in (0, 1, 3)
    assert extension_ms == 0 or (first_window_ms == 1 and extension_ms == 2)
    assert output_tokens >= 2
    physical_slots = len(members)
    limits = [m["context"] for m in members]
    if solo or solo_case is not None:
        members = members[:1] if solo_case is None else [m for m in members if m["case"] == solo_case]
        assert len(members) == 1
        control_ids = {members[0]["case"]: control_ids[members[0]["case"]]}
    assert all(m["context"] >= len(m["tokens"]) + output_tokens for m in members)
    bridge_path = here / "heldout_layby_bridge.py"
    spec = importlib.util.spec_from_file_location("heldout_layby_bridge", bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    runner = timing_scheduler(scheduler).PrefillNative
    grants = []
    waits = []
    submitted = {}
    decode_grants = []
    decode_steps = []
    route_records = []
    decode_fields = ("kernel_launches", "router_host_round_trips", "expert_cache_hits", "expert_cache_misses",
                     "expert_upload_bytes", "expert_upload_calls", "small_bf16_projections", "grouped_bf16_launches",
                     "deferred_retained_bytes", "deferred_retained_layers", "pinned_retained_bytes",
                     "pinned_retained_fills", "pinned_retained_packs", "pinned_retained_prepare_ns",
                     "pinned_retained_wait_ns", "joint_q8_layers", "retained_host_hit_bytes")
    gather_fields = ()
    if context.get("profile_gather"):
        gather_fields = ("gathered_upload_waves", "gathered_upload_bytes", "gathered_prepare_ns", "gathered_wait_ns",
                         "gathered_file_reads", "gathered_file_bytes", "registered_direct_bytes", "copy_stream_waves")
        decode_fields += gather_fields
    class Native(runner):
        def joint_step(self, rows):
            if profile_decode:
                start = time.perf_counter_ns()
            result = super().joint_step(rows)
            if context.get("capture_routes"):
                routes=result["expert_routes"]
                assert sorted(layer for layer,_ in routes)==list(range(48))
                assert all(len(ids)==8*len(rows) and all(type(i) is int and 0<=i<384 for i in ids) for _,ids in routes)
                route_records.append({k:result[k] for k in ("batch","starting_positions","tokens","expert_routes","counters")})
            else:
                assert "expert_routes" not in result
            if profile_decode:
                elapsed = time.perf_counter_ns() - start
                decode_steps.append({"native_roundtrip_ms": elapsed / 1e6,
                                     "ranked_visit_layers": result["counters"].get("ranked_visit_layers", 0),
                                     "counts": {k: result["counters"][k] for k in decode_fields if k in result["counters"]}})
            decode_grants.append([(slot, position) for slot, _, position, _ in rows])
            return result

        async def advance(self, slot, tokens, position, emit, decoding):
            if not decoding and position == 0:
                submitted[slot] = asyncio.get_running_loop().time()
            return await super().advance(slot, tokens, position, emit, decoding)

        def step_prompts(self, spans):
            step = super().step_prompts
            profile = {}
            if observe_prompt is None:
                event = step(spans)
            else:
                event, profile["native_process_profile"] = observe_prompt(step, spans)
            grants.append({"spans": [[slot, pos, len(tokens)] for slot, pos, tokens, _ in spans],
                           "emitted_sessions": event["emitted_sessions"],
                           "native_counters": {k: event["counters"][k] for k in COUNTERS if k in event["counters"]},
                           **profile})
            return event
    class WindowedNative(Native):
        async def advance(self, slot, tokens, position, emit, decoding):
            if not decoding:
                if self.prompt_pump is None:
                    self.first_submission = asyncio.get_running_loop().time()
                    self.has_peer = asyncio.Event()
                    self.full = asyncio.Event()
                if len(self.prompts) + 1 >= 2:
                    self.has_peer.set()
                if len(self.prompts) + 1 >= physical_slots:
                    self.full.set()
            return await super().advance(slot, tokens, position, emit, decoding)

        async def wait_until(self, event, budget_ms):
            loop = asyncio.get_running_loop()
            remaining = self.first_submission + budget_ms / 1000 - loop.time()
            if remaining > 0 and not event.is_set():
                try:
                    await asyncio.wait_for(event.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    pass

        async def drain_prompts(self):
            await self.wait_until(self.has_peer if extension_ms else self.full, first_window_ms)
            initial_count = len(self.prompts)
            extended = bool(extension_ms and self.has_peer.is_set() and not self.full.is_set())
            if extended:
                await self.wait_until(self.full, first_window_ms + extension_ms)
            elapsed = (asyncio.get_running_loop().time() - self.first_submission) * 1000
            waits.append({"pending": len(self.prompts), "elapsed_ms": elapsed, "full": self.full.is_set(),
                          "initial_count": initial_count, "extended": extended})
            return await super().drain_prompts()
    cohort = [{"id": m["case"], "seed": i, "start": 0, "turns": [{"kind": "human", "gap_after": None,
              "input_ids": m["tokens"], "new_tokens": len(m["tokens"]), "out_len": output_tokens}]} for i, m in enumerate(members)]
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "http-workload.json"
    save(trace, {"layby_revision": "c2f16a12f939a9ff62cf22e814013a01604b1d90",
                 "source_sha256": sha(here / "routes.json"), "time_factor": 1,
                 "arrivals": "simultaneous", "sessions": cohort})
    for slot in range(physical_slots):
        scheduler.reset(client, slot)
    cls = WindowedNative if first_window_ms else Native
    native = cls(client, step, width, width, True, fill_workspace=True, whole_prompts=whole,
                 coalesce_new_decoders=coalesce_new_decoders)
    scope = {"model": "Inkling 2 Small", **context}
    sample = asyncio.run(bridge.measure(out, native=native, scope=scope, vocab=200058, trace=trace,
                                        limits=limits, record_history=True))
    records = {r["session"]: r for r in read(out / "server-turns.json")}
    rows = [json.loads(l) for l in (out / "turns.jsonl").read_text().splitlines()]
    rows = {r["session"]: r for r in rows if "session" in r}
    names = {m["case"] for m in members}
    assert rows.keys() == records.keys() == control_ids.keys() == names
    assert sample["served"] == len(members) and sample["retried"] == sample["failed"] == sample["censored"] == 0
    users = {}
    for m in members:
        name = m["case"]
        row, observed = rows[name], records[name]
        ids, arrivals = row["client_output_ids"], row["client_arrivals_s"]
        assert ids == observed["output_token_ids"] and len(ids) == len(arrivals) == output_tokens
        assert row["usage"]["prompt_tokens"] == len(m["tokens"]) and row["usage"]["completion_tokens"] == output_tokens
        assert observed["prompt_sha256"] == hashlib.sha256(json.dumps(m["tokens"], separators=(",", ":")).encode()).hexdigest()
        assert arrivals[0] == row["ttft"] > 0 and all(a <= b for a, b in zip(arrivals, arrivals[1:]))
        assert arrivals[-1] > arrivals[0]
        users[name] = {"slot": observed["slot"], "ttft_s": arrivals[0], "second_token_gap_s": arrivals[1]-arrivals[0],
                       "decode_tok_s": (output_tokens-1)/(arrivals[-1]-arrivals[0]), "client_arrivals_s": arrivals,
                       "ids": ids, "same_as_inprocess_control": ids == control_ids[name]}
    ends = {slot: 0 for slot in range(physical_slots)}
    for grant in grants:
        for slot, position, count in grant["spans"]:
            assert position == ends[slot] and count > 0
            ends[slot] += count
    assert len({u["slot"] for u in users.values()}) == len(members)
    assert all(ends[users[m["case"]]["slot"]] == len(m["tokens"]) for m in members)
    assert set(submitted) == {u["slot"] for u in users.values()}
    earliest = min(submitted.values())
    result = {**context, "users": users, "grants": grants, "logical_width": width, "whole_prompts": whole,
              "first_window_ms": first_window_ms, "extension_ms": extension_ms, "prompt_waits": waits,
              "physical_slots": physical_slots, "output_tokens": output_tokens, "coalesce_new_decoders": coalesce_new_decoders,
              "decode_batch_sizes": dict(native.batch_sizes),
              "decode_grants": decode_grants,
              "decode_counters": {key: native.shared_counters[key] for key in
                  ("small_bf16_projections", "grouped_bf16_launches", "expert_upload_bytes", "expert_upload_calls")},
              "prompt_enqueue_ms": {u["slot"]: (submitted[u["slot"]] - earliest) * 1000 for u in users.values()},
              "client_peak_inflight": sample["client_peak_inflight"], "ttft_p50_s": sample["first"]["ttft_p50_s"],
              "ttft_p95_s": sample["first"]["ttft_p95_s"], "aggregate_tok_s": sample["aggregate_wall_tok_s"],
              "decode_p50_tok_s": median(u["decode_tok_s"] for u in users.values()),
              "all_ids_match_control": all(u["same_as_inprocess_control"] for u in users.values()),
              "parent_driver_sha256": DRIVER_SHA, "parent_bridge_sha256": BRIDGE_SHA,
              "driver_sha256": sample["replay_sha256"], "bridge_sha256": sha(bridge_path),
              "client_turns_sha256": sample["turns_sha256"], "server_turns_sha256": sample["server_turns_sha256"]}
    if profile_decode:
        assert len(decode_steps) == len(decode_grants)
        for key in decode_fields:
            assert sum(r["counts"].get(key, 0) for r in decode_steps) == native.shared_counters.get(key, 0)
        result["decode_steps"] = decode_steps
        if gather_fields:
            result["gather_fields"] = list(gather_fields)
    if context.get("capture_routes"):
        archive=out/"expert-routes.json.gz"
        archive.write_bytes(gzip.compress(json.dumps(route_records,separators=(",",":")).encode(),compresslevel=2,mtime=0))
        result["expert_route_archive_sha256"]=sha(archive)
    save(out / "http-result.json", result)
    return result


if __name__ == "__main__":
    prepare(*(Path(s) for s in sys.argv[1:]))
