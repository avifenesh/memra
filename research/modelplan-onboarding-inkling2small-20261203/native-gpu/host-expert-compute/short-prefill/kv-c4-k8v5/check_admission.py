"""Check the Mel tensor geometry and exercise both native-ready handoff paths on CPU."""

from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent


def checkpoint_geometry(source):
    complete = json.loads((source / 'complete.json').read_bytes())
    assert complete['revision'] == '16555f40a5860090da898f1bafec667a271fc402'
    counts = Counter()
    headers = {}
    dense = []
    for path in sorted(source.glob('*.safetensors')):
        with path.open('rb') as stream:
            length, = struct.unpack('<Q', stream.read(8))
            header = stream.read(length)
        headers[path.name] = hashlib.sha256(header).hexdigest()
        tensors = json.loads(header)
        for name in tensors:
            if not name.endswith('.trellis'):
                continue
            if '.mlp.experts.' not in name:
                dense.append(name)
                continue
            stem, _, _ = name.rpartition('.')
            weight = stem.rsplit('.', 1)[-1]
            dims = [tensors[stem + '.' + scale]['shape'][0] for scale in ('suh', 'svh')]
            assert dims == ([2304, 4608] if weight == 'w2' else [4608, 2304])
            counts[weight] += 1
    assert len(headers) == 29 and not dense and counts == {key: 48 * 384 for key in ('w1', 'w2', 'w3')}, counts
    return dict(checkpoint=complete['revision'], header_hashes=headers, projection_counts=counts,
                dense_exl3_projections=len(dense))


def check(trial, mode, width, buffer_bytes, share, reject=False):
    contexts = [262144, 820, 820, 820]
    capacity = 1151
    def states(group):
        return [cap * 256 * group + min(cap, capacity) * 1280 * group + 12976128 for cap in contexts]
    cfg = SimpleNamespace(CAP=contexts[0], ring_price=lambda *_: dict(ring_bytes=capacity * 87040, states=states(68)))
    spec = dict(full_kv_bytes=262144 * 17408, device_resident_ids=[[1, 2], [3]], full_layers=[1],
                shared_top8_upload_bytes=1234, resident_payload=2345, shards=[{'file': 'device'}, {'file': 'host'}],
                retained_tmpfs_pages={'host': 999999})
    price = dict(normalization_workspace_bytes=55, physical_projection_bytes=66)
    fmt = 'q8_group32_f16_scale' if mode == 'q8' else 'k8_v5_group32_f16_scale'
    group = 68 if mode == 'q8' else 56
    event = dict(context=262144, chunk=width, fixed_experts=3, attention_score_rows=1, full_kv_format=fmt,
                 window_kv_format=fmt, full_kv_bytes=262144 * 256 * group, window_kv_bytes=capacity * 1280 * group,
                 session_contexts=contexts, session_state_bytes=states(group), normalization_workspace_bytes=55,
                 projection_workspace_bytes=66, exl3_rotation_bytes=[buffer_bytes] * 2, exl3_uses_mix_tail=share,
                 resident_expert_layers=1, shared_expert_upload_bytes=1234, expert_preload_bytes=2345,
                 log_scaling_n_floor=8192, expert_codebook='mul1', exl3_settings=dict(expert_pair_tile=1024,
                 packed_window_tile=128, resident_routing=True))
    @contextmanager
    def mount(plan):
        plan['retained_tmpfs_pages'] = dict(host=150)
        yield 10, 100
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        (dest / 'runtime').mkdir()
        (dest / 'runtime/cache-format').write_text(mode)
        waves = []
        def fill(base, target, plan, wave, progress, nonweight):
            waves.append(wave)
            return dict(objects=[wave])
        model = SimpleNamespace(BASE=None, FIXTURE=None, mounted=mount, fill_wave=fill,
                                check_event=lambda *_: event, restore_metadata=Mock(), tmpfs_used=lambda *_: 110,
                                memory=lambda *_: dict(MemAvailable=50, SwapTotal=0), handoff=Mock(return_value=dict(ready=event)))
        proc = subprocess.Popen(['sleep', '30'])
        try:
            loader = SimpleNamespace(serve_model=lambda *_args, **_kwargs: nullcontext(proc))
            try:
                with trial.load_mixed(cfg, loader, model, spec, price, dest, width, contexts) as native:
                    assert native is proc and json.loads((dest / 'ready.json').read_bytes())['ready'] == event
                    assert waves == (['device'] if mode == 'q8' else ['device', 'host'])
                    assert model.handoff.called == (mode == 'q8') and model.restore_metadata.called == (mode == 'k8v5')
                    assert not reject
            except ValueError as error:
                assert reject and 'exl3_' in str(error) and waves == ['device'] and not model.handoff.called
        finally:
            proc.send_signal(signal.SIGCONT)
            proc.terminate()
            proc.wait()
    return dict(mode=mode, width=width, shared=share, rotation_bytes_each=buffer_bytes, admitted=not reject)


if __name__ == '__main__':
    geometry = checkpoint_geometry(Path(sys.argv[1]))
    module = importlib.util.spec_from_file_location('trial', HERE / 'focused_serving.py')
    trial = importlib.util.module_from_spec(module)
    unused = ('host_budget_serving', 'gather_affinity', 'placement_trial', 'quality_helpers', 'visit_serving')
    helpers = Mock(save=lambda path, data: path.write_text(json.dumps(data)))
    with patch.dict(sys.modules, {**{key: Mock() for key in unused}, 'serving_helpers': helpers}):
        module.loader.exec_module(trial)
    cases = [(1024, 18874368, False, False), (1791, 18874368, False, False), (1792, 4, True, False),
             (2304, 4, True, False), (1024, 4, True, True), (1024, 18874368, True, True)]
    rows = [check(trial, mode, *case) for mode in ('q8', 'k8v5') for case in cases]
    print(json.dumps(dict(**geometry, trials=rows, native_commit='a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e',
                          scope='CPU handoff fixture with actual checkpoint geometry. GPU timings require the serving run.'), indent=2))
