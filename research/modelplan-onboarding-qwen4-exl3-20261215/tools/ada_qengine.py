"""Fresh-state QEngine 2.4.0 (qflash_q35) token-ID and raw-logit probe."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

import numpy as np


def draft_counters(engine, slot):
    # qe_draft_stats counts both neural engines in the same two columns.
    values = (ctypes.c_longlong * 5)()
    engine.lib.qe_draft_stats(engine.h, slot, values)
    return tuple(values)


def rows(path):
    with path.open("rb") as f:
        def word():
            return struct.unpack("<I", f.read(4))[0]
        count = word()
        if not 1 <= count <= 4096:
            raise ValueError("invalid row count")
        for _ in range(count):
            n = word()
            if not 0 < n <= 4096:
                raise ValueError("invalid length")
            yield list(struct.unpack(f"<{n}I", f.read(4*n)))
        if f.read(1):
            raise ValueError("trailing panel data")


def start(engine, ids, depth, limit, capture):
    if not ids or len(ids) + limit > engine.max_t or not all(0 <= i < 248077 for i in ids):
        raise ValueError("invalid input or insufficient context")
    engine.reset()
    begin = perf_counter()
    slot = engine.start_begin(ids, k=depth)
    engine.set_sampling(0)
    if depth == 0 or os.environ.get("FLASH_LOOKUP") == "0":
        engine.set_no_lookup(slot)
    if capture:
        engine.mask_buffer(slot).fill(0xffffffff)
        engine.constrain(slot)
        engine.capture_logits(slot)
    while not engine.prefill_more(4096, slot):
        pass
    first, reused, active = engine.start_finish(slot)
    ttft = perf_counter() - begin
    if active != slot or reused or engine.last_copied() or engine.last_from_archive() or first < 0:
        raise RuntimeError(f"invalid start: {slot=} {active=} {reused=} {first=}")
    # qe_start_finish_slot clears remain. The server sets the budget *after*
    # this call, subtracting the token that the prefill has already supplied.
    engine.set_limit(slot, limit - 1)
    return slot, first, begin, ttft


def generate(engine, case, depth):
    limit = case["limit"]
    slot, first, begin, ttft = start(engine, case["ids"], depth, limit, False)
    tokens = [first]
    widths = []
    try:
        before = draft_counters(engine, slot)
        while len(tokens) < limit and tokens[-1] not in (248046, 248044):
            batch = engine.step()
            if not batch or len(batch) > limit - len(tokens):
                raise RuntimeError(f"empty step or exceeded budget: {len(tokens)}+{len(batch)}/{limit}")
            widths.append(len(batch))
            for token in batch:
                tokens.append(token)
                if token in (248046, 248044) or len(tokens) == limit:
                    break
        wall = perf_counter() - begin
        after = draft_counters(engine, slot)
        steps, drafted, accepted, looked, hits = (x-y for x,y in zip(after,before))
        rounds = len(widths)
        if (steps != rounds or sum(widths) != rounds + accepted + hits
                or not 0 <= accepted <= drafted or not 0 <= hits <= looked
                or (not depth and (drafted or looked)) or (os.environ.get("FLASH_LOOKUP") == "0" and looked)):
            raise RuntimeError(f"inconsistent step counters: {before=} {after=} {rounds=}")
        n = len(tokens)
        stop = None
        if tokens[-1] in (248046, 248044):
            tokens.pop()
            stop = len(tokens)
        over = 1 + sum(widths) - n
        if over and (stop is None or over >= widths[-1]):
            raise RuntimeError("unexplained unconsumed tokens")
        if any(not 0 <= t < 248077 for t in tokens):
            raise RuntimeError("invalid generated ID")
        return dict(kind=case["kind"], name=case["name"], prompt=len(case["ids"]),
                    tokens=tokens, processed=n, stop=stop, cached=0, wall_s=wall,
                    ttft_s=ttft, decode_s=wall-ttft, token_times_s=[], spec=None,
                    rounds=rounds, neural_drafted=drafted, neural_accepted=accepted,
                    lookup_drafted=looked, lookup_accepted=hits, step_tokens=widths, after_stop=over)
    finally:
        engine.release(slot)


def debug_logits(engine):
    """The unconstrained head after exact top-R scatter (or the full INT8 head)."""
    read = engine.lib.qe_debug_logits
    read.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    read.restype = ctypes.c_int
    scores = np.empty(engine.vocab(), dtype=np.float32)
    n = read(engine.h, scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    if n != scores.size or n != 248320 or not np.isfinite(scores).all():
        raise ValueError(f"bad vocabulary: {n} values, {np.isfinite(scores).sum()} finite")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, default=0, choices=range(8))
    parser.add_argument("--lib", type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(a.repo / "server"))
    from engine import Engine
    lib = a.lib or a.repo / "build-89/libqflash_q35.so"
    capture = a.inputs.suffix == ".ids"
    if capture and a.depth:
        parser.error("use depth 0 for logits")
    cfg = dict(kind="config", depth=a.depth, binary=hashlib.sha256(lib.read_bytes()).hexdigest(),
               inputs=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
               settings={k:v for k,v in os.environ.items() if k in {
                    "FLASH_DFLASH", "FLASH_DFLASH_MODEL", "FLASH_MAX_SEQS", "FLASH_KV_BITS",
                    "FLASH_DFLASH_MODE", "FLASH_DFLASH_ADAPT", "FLASH_DFLASH_B", "FLASH_LOOKUP",
                    "FLASH_HEAD4R", "FLASH_HEAD_INT8", "FLASH_MTP_CONF", "FLASH_DFLASH_LOG"}},
               limit_after_prefill=True, head_api="qe_debug_logits" if capture else None)
    t = perf_counter()
    engine = Engine(str(a.model), devices="0", max_t=16384, lib_path=str(lib))
    try:
        engine.lib.qe_draft_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
        engine.lib.qe_draft_stats.restype = None
        if (engine.vocab() != 248320 or not engine.caps["chunked"]
                or not {"qe_reset", "qe_set_limit", "qe_set_no_lookup"} <= engine.fns):
            raise RuntimeError("unexpected model or API")
        cfg.update(load_s=perf_counter()-t, context=engine.max_t, kv_in_ram=engine.kv_in_ram)
        if capture:
            with a.output.open("xb") as out:
                for i, ids in enumerate(rows(a.inputs)):
                    slot, token, _, _ = start(engine, ids, 0, 1, False)
                    try:
                        x = debug_logits(engine)
                        if x[token] != x.max():
                            raise ValueError(f"missing, masked or inconsistent raw logits: {i}")
                        out.write(x.astype("<f4", copy=False).tobytes())
                    finally:
                        engine.release(slot)
                    cfg["rows"] = i + 1
            print(json.dumps(cfg), flush=True)
        else:
            with a.output.open("x") as out:
                print(json.dumps(cfg), file=out, flush=True)
                for case in map(json.loads, a.inputs.read_text().splitlines()):
                    print(json.dumps(generate(engine, case, a.depth)), file=out, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
