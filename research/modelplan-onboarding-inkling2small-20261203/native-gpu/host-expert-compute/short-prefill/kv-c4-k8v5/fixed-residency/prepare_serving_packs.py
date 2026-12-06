"""Prepare and verify host packs for both C4 resident maps using the serving loader's byte order."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.request import urlopen


CHECKPOINT = '16555f40a5860090da898f1bafec667a271fc402'
HELPERS = {'host_pack.py': '652f64479de2665d7fedaff25b4177f4aea1c86a60b2086f03875aa727f24f0a',
           'variant_pack.py': '3f56e0b0fc0f22d947d793f44f3f1c4bb22c9945787d7611851de4d6dafb5f2c'}
MANIFESTS = {'control': 'd00898a3b5e4ee6c011071c5045d4a84033b606b5dd8b622210850099222d84a',
             'swaps': 'cdc57b465a09fd6af756b9bfb909661b1945da721fa088d9d7217a45c0bcfe30'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(entry, target):
    source = f'https://huggingface.co/mel-bw/Inkling-2-Small-EXL3-3.17bpw/resolve/{CHECKPOINT}/{entry["file"]}'
    actual = hashlib.sha256()
    with urlopen(source, timeout=110) as remote, target.open('wb') as stream:
        if remote.status != 200:
            raise ValueError(f'incomplete publisher response: {remote.status}')
        for block in iter(lambda: remote.read(4 << 20), b''):
            stream.write(block)
            actual.update(block)
        if stream.tell() != entry['source_bytes'] or actual.hexdigest() != entry['source_sha256']:
            raise ValueError(f'publisher object failed verification: {entry["file"]}')


def prepare(cache, helpers, manifests, seeds, allow_publisher):
    assert all(digest(helpers / name) == identity for name, identity in HELPERS.items())
    sys.path.insert(0, str(helpers.resolve()))
    from host_pack import capture, copy_span, pack_path
    from variant_pack import slices_for
    plans = {}
    for arm, path in manifests.items():
        assert digest(path) == MANIFESTS[arm]
        plans[arm] = json.loads(path.read_bytes())
        assert plans[arm]['checkpoint'] == CHECKPOINT
    source_entries = {}
    required = {}
    for plan in plans.values():
        assert sorted(item['file'] for item in plan['objects']) == ['model-00002.safetensors', 'model-00026.safetensors']
        for entry in plan['objects']:
            name = entry['file']
            prior = source_entries.setdefault(name, entry)
            assert all(entry[key] == prior[key] for key in ('source_sha256', 'source_bytes', 'metadata_sha256', 'host_sha256', 'ranges'))
            for pack in (entry, entry['extra']):
                key = pack['host_sha256']
                previous = required.setdefault(name, {}).setdefault(key, pack)
                assert pack['ranges'] == previous['ranges'] and pack['host_bytes'] == previous['host_bytes']
    cache.mkdir(parents=True, exist_ok=True)
    generations, verified = {}, {}
    for name, needed in required.items():
        entry = source_entries[name]
        missing = []
        for identity, pack in needed.items():
            path = pack_path(cache, pack)
            if path.is_file() and path.stat().st_size == pack['host_bytes'] and digest(path) == identity:
                generations[identity] = 'existing'
                continue
            seed = pack_path(seeds, pack)
            if pack['host_bytes'] == 0 or seed.exists():
                # capture uses an exclusive per-digest lock, temporary output and atomic rename.
                packed = dict(file=name, ranges=[[0, pack['host_bytes']]], source_bytes=pack['host_bytes'],
                              host_sha256=identity, host_bytes=pack['host_bytes'])
                capture(seed if pack['host_bytes'] else Path('/dev/null'), cache, packed)
                generations[identity] = 'verified seed' if pack['host_bytes'] else 'empty delta'
            else:
                missing.append(pack)
        if missing:
            if not allow_publisher:
                raise FileNotFoundError(f'missing verified packs for {name}')
            with tempfile.TemporaryDirectory(prefix='publisher-', dir=cache) as tmp:
                source = Path(tmp) / name
                download(entry, source)
                for pack in missing:
                    capture(source, cache, dict(entry, **pack))
                    generations[pack['host_sha256']] = 'verified publisher'
        print('verified packs', name, flush=True, file=sys.stderr)
    for arm, plan in plans.items():
        verified[arm] = {}
        for entry in plan['objects']:
            variant, = entry['variants']
            assert variant['placements'] == [plan['placement_sha256']]
            layout = slices_for(entry, variant)
            retained = hashlib.sha256()
            with ExitStack() as stack:
                streams = {pack['host_sha256']: stack.enter_context(pack_path(cache, pack).open('rb'))
                           for pack in (entry, entry['extra'])}
                for identity, offset, _, length in layout:
                    copy_span(streams[identity].fileno(), offset, length, retained)
            size = sum(part[3] for part in layout)
            if (retained.hexdigest(), size) != (variant['host_sha256'], variant['host_bytes']):
                raise ValueError(f'reconstructed host bytes differ for {arm} {entry["file"]}')
            verified[arm][entry['file']] = dict(retained_bytes=size, retained_sha256=retained.hexdigest(), slices=len(layout))
    return dict(checkpoint=CHECKPOINT, manifests=MANIFESTS, helper_sha256=HELPERS, packs=generations, arms=verified,
                scope='On-disk bytes reconstructed in the serving loader order. Native state and request timing require serving.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'helpers', 'control', 'swaps', 'seeds', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--allow-publisher', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    with args.output.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        result = prepare(args.cache, args.helpers, {'control': args.control, 'swaps': args.swaps}, args.seeds, args.allow_publisher)
        result.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - start)
        temp = args.output.with_suffix('.pending')
        temp.write_text(json.dumps(result, indent=2) + '\n')
        os.replace(temp, args.output)
