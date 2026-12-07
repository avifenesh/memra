"""Collect the offline build and run the fixed-checkpoint four-client crossover under the sponsored lease."""
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / 'c4-q8-joint-shortlist'))
from collect_build import collect
sys.path.insert(0, str(SHORT / 'c4-q8-scaling'))
from reconcile_scaling import BASE, module


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def prepare():
    epilogues = SHORT / 'c4-q8-joint-epilogues'
    parent = read(epilogues / 'cache-build.json')
    chain = read(epilogues / 'native-lineage.json')
    assert parent['parent_commit'] == chain[-1]['native_commit']
    assert sha(epilogues / 'native.patch') == parent['digests']['native.patch']
    chain.append(dict(parent_commit=parent['parent_commit'], native_commit=parent['native_commit'],
                      native_patch_sha256=parent['digests']['native.patch']))
    current = (HERE / 'native.commit').read_text().strip()
    baseline = SHORT / 'c4-q8-joint-shortlist'
    protocol = read(HERE / 'protocol-check.json')
    assert protocol['driver_sha256'] == sha(HERE / 'focused_serving.py')
    assert protocol['analyzer_sha256'] == sha(HERE / 'gate_trace.py') and protocol['interval_check']['rejected_premature_down']
    assert protocol['report_sha256'] == sha(baseline / 'c4-joint-shortlist.json')
    assert [r['replayed_split_waves'] for r in protocol['windows']] == [44, 52]
    operator = SHORT / 'c4-q8-plane-uploads'
    exact = read(operator / 'gpu-verification.json')
    assert exact['proceed_to_serving'] and exact['report_sha256'] == sha(operator / 'plane-report.json')
    collect(HERE, 'bench-runs/memra-inkling2-small/kv-precision/c4-q8-early-gate',
            '/home/avifenesh/projects/inference/memra-inkling2-early-gate', current, parent['native_commit'],
            ('scattered_host_spans_preserve_all_expert_fields_and_bits',))
    if not (HERE/'cache-build.json').exists():
        return
    build = read(HERE/'cache-build.json')
    assert all(sha(HERE/name) == digest for name, digest in build['digests'].items())
    lineage = HERE/'native-lineage.json'
    temp = lineage.with_suffix('.pending')
    temp.write_text(json.dumps(chain, indent=2) + '\n')
    temp.replace(lineage)
    assets = {name: HERE/name for name in ('run.py','focused_serving.py','gate_trace.py','native-lineage.json',
                                            'cache-build.json','visit-retention.native')}
    assets.update({'late_cpu.py': SHORT/'c4-q8-gather-vector/late_cpu.py', 'select_control.py': SHORT/'c4-q8-joint-resident/select_control.py',
                   'heldout_http.py': SHORT/'c4-q8-grouped-retained/heldout_http.py',
                   'pinned-result.json': SHORT/'c4-q8-pinned-retained/c4-transfer.json',
                   'joint-parent.json': baseline/'c4-joint-shortlist.json', 'joint-parent-http.json': baseline/'http-verification.json',
                   'eight-projections.json': SHORT/'c4-q8-residual-projections/c4-cold-router.json',
                   'plane-geometry.json': operator/'plane-geometry.json'})
    return assets


def run():
    assets = prepare()
    if assets is None:
        return
    collector = module('early_gate_collector', BASE/'reconcile.py')
    collector.reconcile_lane(HERE, assets, 'c4-early-gate','c4-error')
    if not (HERE/'grouped-early_gate-verified.json').exists():
        sys.path.insert(0, str(SHORT/'c4-q8-grouped-retained'))
        from collect_pairs import main as collect_http
        collect_http(HERE, 'c4-early-gate.json')
    report = HERE/'c4-early-gate.json'
    if report.exists() and read(report)['phase'] == 'complete' and read(report).get('activity'):
        from check_hardware_trace import collect_trace
        collect_trace(HERE, read(report))


if __name__ == '__main__':
    with (HERE/'trial.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        run()
