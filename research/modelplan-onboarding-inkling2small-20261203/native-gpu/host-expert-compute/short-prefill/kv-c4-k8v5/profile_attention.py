"""Attribute ordered attention launches from a C8 RTX trace to the four C4 prompts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def analyze(trace, geometry, protocol):
    raw = gzip.decompress(trace.read_bytes()) if trace.suffix == '.gz' else trace.read_bytes()
    capture_hash = hashlib.sha256(raw).hexdigest()
    assert capture_hash == geometry['capture_sha256'] and geometry['captured_decode_steps'] == 1
    panel = geometry['panel']
    selected = [next(i for i, row in enumerate(panel) if row['case'] == name) for name in protocol['cases']]
    assert len(panel) == 8 and len(set(selected)) == protocol['concurrency'] == 4
    lines = raw.decode().splitlines()
    assert lines[-1] == '# end\tdropped=0\tmalformed=0'
    events = sorted([row.split('\t') for row in lines[:-1]], key=lambda v: int(v[0]))
    assert len({tuple(v[2:4]) for v in events}) == 1
    layers, pairs = [], []
    for start, end, _, _, _, _, symbol in events:
        duration = int(end) - int(start)
        assert duration >= 0
        if 'ink2g_attn_scores_kernel' in symbol:
            assert not pairs or len(pairs[-1]) == 2
            pairs.append([duration])
        elif 'ink2g_attn_fold_kernel' in symbol:
            assert pairs and len(pairs[-1]) == 1
            pairs[-1].append(duration)
        elif 'ink2g_route_kernel' in symbol:
            assert len(pairs) == len(panel) and all(len(pair) == 2 for pair in pairs)
            layers.append([pairs[i] for i in selected])
            pairs = []
    assert len(layers) == 48 and not pairs
    score = sum(s for layer in layers for s, _ in layer)
    fold = sum(f for layer in layers for _, f in layer)
    ideal = sum(max(s for s, _ in layer) + max(f for _, f in layer) for layer in layers)
    return dict(checkpoint=geometry['checkpoint'], capture_sha256=capture_hash,
                source_commit=geometry['source_commit'], recorded_clients=len(panel),
                recorded_cache='Q8 keys and Q8 values', captured_decode_steps=1,
                selected=[dict(slot=i, **panel[i]) for i in selected],
                covered_layers=len(layers), observed_score_ns=score, observed_fold_ns=fold,
                serial_launches=2 * len(selected) * len(layers), modeled_joint_launches=2 * len(layers),
                modeled_per_layer_perfect_overlap_ns=ideal,
                modeled_savings_ns=score + fold - ideal,
                score_fold_ns_by_layer_and_selected_slot=layers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('geometry', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    report = analyze(args.trace, json.loads(args.geometry.read_bytes()), json.loads(args.trial.read_bytes())['protocol'])
    print(json.dumps(report, indent=2))
