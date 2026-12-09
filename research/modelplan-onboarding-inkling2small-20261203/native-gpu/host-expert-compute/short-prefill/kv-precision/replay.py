"""Compare group-32 cache formats at identical captured Inkling attention states."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ((8, 8), (8, 5), (5, 8), (8, 4), (4, 8), (4, 4), (4, 5), (5, 4), (5, 5))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def round_trip(x, bits):
    groups = x.reshape(-1, 32)
    limit = (1 << (bits - 1)) - 1
    scale = (np.abs(groups).max(axis=1, keepdims=True) / np.float32(limit)).astype("<f2")
    divisor = np.where(scale == 0, np.float32(1), scale.astype("f4"))
    codes = np.rint(groups / divisor).clip(-limit, limit).astype("i1")
    if bits == 8:
        packed = codes.view("u1")
        unpacked = packed.copy().view("i1")
    else:
        biased = (codes + limit).astype("u1")
        low = biased & 15
        nibbles = low[:, ::2] | low[:, 1::2] << 4
        packed = nibbles
        if bits == 5:
            high = np.packbits(biased >> 4, axis=1, bitorder="little")
            packed = np.column_stack([nibbles, high])
        unpacked = np.empty_like(biased)
        unpacked[:, ::2] = packed[:, :16] & 15
        unpacked[:, 1::2] = packed[:, :16] >> 4
        if bits == 5:
            unpacked |= np.unpackbits(packed[:, 16:], axis=1, bitorder="little") << 4
        unpacked = unpacked.astype("i1") - limit
    wire = np.column_stack([scale.view("u1"), packed])
    assert wire.shape == (len(groups), 2 + bits * 4)
    np.testing.assert_array_equal(unpacked, codes)
    scales_read = np.ascontiguousarray(wire[:, :2]).view("<f2").astype("f4")
    return (unpacked * scales_read).reshape(x.shape)


def distribution(q, keys, bias, sink):
    heads, channels = q.shape
    length, kv_heads, _ = keys.shape
    queries = q.reshape(kv_heads, heads // kv_heads, channels)
    scores = np.matmul(queries, keys.transpose(1, 2, 0)).reshape(heads, length)
    scores = scores / np.sqrt(channels) + bias
    scores = np.column_stack([scores, sink])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def attend(weights, values):
    length, kv_heads, channels = values.shape
    heads = len(weights)
    live = weights[:, :length].reshape(kv_heads, heads // kv_heads, length)
    return np.matmul(live, values.transpose(1, 0, 2)).reshape(heads, channels)


def capture(path, expected_hash, table, old):
    assert digest(path) == expected_hash == old["sha256"]
    with np.load(path, allow_pickle=False) as z:
        q, k, v, rel, sink, eager = (z[n] for n in ("q", "k", "v", "rel", "sink", "eager_output"))
        t = z["table"] if table is None else table
        bias = rel.astype("f8") @ t[:, len(k) - 1::-1].astype("f8")
        q = q.astype("f8")
        weights = distribution(q, k.astype("f8"), bias, sink)
        target = attend(weights, v.astype("f8"))
        energy = float(np.square(target).sum())
        encoded_k = {bits: round_trip(k, bits).astype("f8") for bits in (4, 5, 8)}
        encoded_v = {bits: round_trip(v, bits).astype("f8") for bits in (4, 5, 8)}
        scores = {bits: distribution(q, plane, bias, sink) for bits, plane in encoded_k.items()}
        winners = weights.argmax(axis=1)
        live_winner = winners != len(k)
        routing = {}
        for bits, probs in scores.items():
            moved_mass = np.abs(weights - probs).sum(axis=1) / 2
            routing[str(bits)] = dict(heads=len(q), live_winners=int(live_winner.sum()),
                                      winner_changes=int((winners != probs.argmax(axis=1)).sum()),
                                      live_winner_changes=int(np.count_nonzero(live_winner & (winners != probs.argmax(axis=1)))),
                                      max_head_tv=float(moved_mass.max()))
        rows = {}
        for key_bits, value_bits in ARMS:
            y = attend(scores[key_bits], encoded_v[value_bits])
            error = float(np.square(y - target).sum())
            rows[f"K{key_bits}/V{value_bits}"] = dict(
                squared_error=error, nmse=error / energy,
                mean_attention_tv=float(np.abs(scores[key_bits] - weights).sum(axis=1).mean() / 2),
            )
            if key_bits == value_bits == 8:
                np.testing.assert_allclose(np.sqrt(error / energy),
                                           old["q8_vs_float_cache"]["relative_l2"], rtol=3e-4)
                # Window fixtures carry an FP eager output. Global fixtures carry a Q8 eager output.
                eager_target = target if table is not None else y
                assert np.linalg.norm(eager - eager_target) / np.linalg.norm(eager) < 1e-4
    return dict(source_sha256=expected_hash, keys=len(k), heads=len(q),
                reference_squared_norm=energy, key_attention=routing, arms=rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("window", type=Path)
    args.add_argument("global_dir", type=Path)
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    window_manifest = opts.window / "capture.json"
    manifest = json.loads(window_manifest.read_bytes())
    table_path = opts.window / "table.npy"
    assert digest(table_path) == manifest["table_sha256"]
    table = np.load(table_path, allow_pickle=False)
    oracle = opts.global_dir.parent / "operator-quality.json"
    old = json.loads(oracle.read_bytes())
    captures = {"window": {}, "global": {}}
    for prompt in manifest["prompts"].values():
        for item in prompt["rows"]:
            path = opts.window / item["file"]
            captures["window"][path.stem] = capture(path, item["sha256"], table, old["sliding"][path.stem])
    for path in sorted(opts.global_dir.glob("*.npz")):
        identity = json.loads(path.with_suffix(".json").read_bytes())
        captures["global"][path.stem] = capture(path, identity["sha256"], None, old["global_rows"][path.stem])
    assert tuple(map(len, captures.values())) == (25, 2)
    groups = {}
    for group, items in captures.items():
        rows = list(items.values())
        groups[group] = {
            arm: sum(r["arms"][arm]["squared_error"] for r in rows) /
                 sum(r["reference_squared_norm"] for r in rows) for arm in rows[0]["arms"]
        }
    result = dict(scope="CPU attention-output replay at captured states. No autoregressive feedback.",
                  implementation_sha256=digest(Path(__file__)), reference_sha256=digest(oracle),
                  window_manifest_sha256=digest(window_manifest), pooled_nmse=groups, captures=captures)
    opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
