"""Replay the request writer and validate projection attribution on archived CUPTI grants."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Admission:
    def __init__(self, *args, **kwargs):
        pass

    def write(self, line):
        return json.loads(line)


def replay():
    driver = HERE / 'focused_serving.py'
    definitions = ast.parse(driver.read_text(), str(driver))
    definitions.body = [item for item in definitions.body if getattr(item, 'name', '') in ('ProjectionAdmission', 'projection_times')]
    symbols = {'Admission': Admission, 'ARMS': ('stock', 'tuned'), 'json': json}
    exec(compile(definitions, str(driver), 'exec'), symbols)
    request = symbols['ProjectionAdmission']
    for tuned in (False, True):
        client = request(None, tuned)
        for req, eligible in (({'prefill_sessions': [[0, 0, [1, 2], True]]}, False), ({'tokens': [9]}, False),
                              ({'append': True, 'tokens': [19]}, True), ({'append': True, 'tokens': [9, 8]}, False)):
            emitted = client.write(json.dumps(req))
            assert emitted == dict(req, router_shortlist=True, solo_bf16_projections=tuned and eligible)
    prior = json.loads((HERE.parent/'c1-q8-router/c1-trace.json').read_bytes())
    stock = [deepcopy(row) for row in prior['activity']['steps'] if row['arm'] == 'shortlist']
    assert len(stock) == 4
    for row in stock:
        row['arm'] = 'stock'
    tuned = deepcopy(stock)
    for row in tuned:
        row['arm'] = 'tuned'
        [old] = [k for k in row['kernels_by_time'] if 'ink2g_gemv_bf16_kernel<9, true>' in k['kernel']]
        old['calls'] = 9
        row['kernels_by_time'].extend([dict(kernel='ink2g_solo_bf16_kernel<4, 2>', calls=40, milliseconds=0),
                                       dict(kernel='ink2g_solo_bf16_kernel<2, 4>', calls=48, milliseconds=0)])
    evidence = dict(steps=stock+tuned)
    pairs = symbols['projection_times'](evidence)
    assert len(pairs) == 4 and all(p['same_expert_work'] and p['same_output'] for p in pairs)
    tuned[0]['kernels_by_time'][-1]['calls'] -= 1
    try:
        symbols['projection_times'](evidence)
    except AssertionError:
        pass
    else:
        raise AssertionError('Missing native router projection was accepted')
    return dict(driver_sha256=sha256(driver.read_bytes()).hexdigest(), selector_cases=8, replayed_positions=4,
                missing_projection_rejected=True, source='Archived stock CUPTI rows and synthetic dispatch counts for the tuned arm. Actual tuned counts require serving.')


if __name__ == '__main__':
    print(json.dumps(replay(), indent=2))
