"""Exercise the dense W8 receipt checks on CPU with simulated dispatch records."""

from copy import deepcopy
import json
from pathlib import Path
import re

import ada_dense8_screen as screen

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "tether/prefix/replay"


def sample(width=0):
    windows = [0] * 63
    if width:
        windows[width - 1] = 310
    return dict(slabs=160, windows=310, bf16_bytes=2_818_048_000, freed_bytes=1_320_919_040,
                lazy_bytes=0, packed_calls=160 if width else 0, rebuilt_windows=310 if width else 0,
                packed_windows=windows)


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, AssertionError):
        return
    raise AssertionError("corruption escaped")


def replay():
    # Use existing BF16 transcript geometry and deliberately synthetic W8 counters.
    fake_binary = Path(__file__)
    pattern = [tuple(map(int, row.split(","))) for row in (REPLAY / "pattern.csv").read_text().splitlines()]
    screen.check(screen.PATTERN == pattern, "different replay schedule")
    for mt in (0, 1):
        text = (REPLAY / f"rewind-bit-replay-mt{mt}.tsv").read_text()
        text = re.sub(r"binary_sha256=[a-f0-9]{64}", f"binary_sha256={screen.sha(fake_binary)}", text)
        fields = {"dense_w8": sample(), "dense_plain": sample(1), "dense_dispatch": sample(5)}
        text += "# dense_pool_bytes=20000000000,18679080960\n"
        text += "".join(f"# {name}={json.dumps(record)}\n" for name, record in fields.items())
        screen.check(screen.rewind(text, fake_binary, mt)["rows"] == 166, "rewind coverage")
        for a, b in (("0\t2\t1\t0\ttrue", "0\t2\t1\t0\tfalse"),
                     ("43\t9\t9\t163\ttrue", "43\t9\t8\t163\ttrue"),
                     ("18679080960", "19999999999"), ("ngram_mapped=true", "ngram_mapped=false"),
                     ("kv_quant=q8_0/q8_0", "kv_quant=f32"), (screen.sha(fake_binary), "0" * 64),
                     (f"gdnmt={mt}", f"gdnmt={1-mt}"),
                     ("# dense_dispatch=", "# dense_plain="), (json.dumps(sample(5)), json.dumps(sample(1)))):
            screen.check(a in text, "missing corruption fixture")
            reject(screen.rewind, text.replace(a, b), fake_binary, mt)


def config(mode):
    pool = 18_679_080_960
    return dict(kind="config", depth=screen.DEPTH[mode], chunk=128, drafter=mode,
                mtp_loaded=mode == "mtp", exl3_trunk_bf16=True, tf32_override=None,
                mtp_defer=False, seams=screen.SEAMS, tokens_in_vocab=248077, draft_width=248320,
                dense_w8=sample(), before_w8_pool_bytes={"used": 20_000_000_000},
                target_pool_bytes={"used": pool},
                loaded_pool_bytes={"used": pool + (787_128_960 if mode == "tether-v4" else 0)})


def generate():
    requests = [dict(name=f"case-{i}", kind="speed", ids=[1, 2, 3], limit=5) for i in range(100)]
    plain = [dict(name=q["name"], kind=q["kind"], prompt=3, capacity=12, tokens=[1, 2, 3, 4, 5],
                  processed=5, stop=None, spec=None, token_times_s=[0] * 5, dense_w8=sample(1))
             for q in requests]
    screen.validate(config("none"), plain, requests, "none")
    for mode in ("mtp", "tether-v4"):
        k = screen.DEPTH[mode]
        cfg = config(mode)
        rows = deepcopy(plain)
        for row in rows:
            row["capacity"] += k
            row["dense_w8"] = sample(4)
            row["spec"] = dict(cutoff=0.35, adaptive=False, fixed_cost=None, rounds=1,
                               drafted=3, accepted=3, accept_hist=[int(i == 3) for i in range(k + 1)],
                               round_wall_ms=[[5, 0.0]], block_widths=[[3, 3]], plain_steps=0, guard_stops=0)
        screen.validate(cfg, rows, requests, mode, plain)
        row = rows[1]
        counters = row["dense_w8"]
        for obj, key, wrong in (
            (cfg, "mtp_loaded", mode != "mtp"), (cfg, "draft_width", 8192), (cfg, "tf32_override", "1"),
            (cfg["loaded_pool_bytes"], "used", 20_000_000_000), (cfg, "dense_w8", sample(1)),
            (counters, "slabs", 159), (counters, "windows", 309), (counters, "lazy_bytes", 1),
            (counters, "bf16_bytes", 0), (counters, "freed_bytes", 0), (counters, "packed_calls", 1),
            (counters, "packed_windows", [0] * 62), (counters, "rebuilt_windows", -1),
            (row, "capacity", 12), (row, "tokens", [1, 2, 3, 4, 6]), (row, "processed", 4),
            (row["spec"], "accepted", 2), (row["spec"], "cutoff", 0.0),
        ):
            original = obj[key]
            obj[key] = wrong
            reject(screen.validate, cfg, rows, requests, mode, plain)
            obj[key] = original
        if mode == "tether-v4":
            row["spec"]["block_widths"] = [[4, 3]]
            reject(screen.validate, cfg, rows, requests, mode, plain)


if __name__ == "__main__":
    screen.check(__debug__, "run without -O")
    replay()
    generate()
    print("CPU contract only: replay, plain, MTP, Tether and corruption checks passed.")
