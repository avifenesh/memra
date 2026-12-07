"""Run the controlled one-stream projection crossover and collect client verification."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE, module


def read(path):
    return json.loads(path.read_bytes())


def main():
    binary = HERE/'cache-build.json'
    if not binary.exists():
        return
    collector = module('solo_projection_collector', BASE/'reconcile.py')
    build = read(binary)
    assert build['native_commit'] == (HERE/'native.commit').read_text().strip()
    assert all(collector.sha(HERE/file) == value for file, value in build['digests'].items())
    registered = read(HERE/'protocol-check.json')
    assert registered['driver_sha256'] == collector.sha(HERE/'focused_serving.py') and registered['missing_projection_rejected']
    previous = SHORT/'c1-q8-router/c1-trace.json'
    assert read(previous.with_name('http-verification.json'))['report_sha256'] == collector.sha(previous)
    assert read(previous)['quality']['measured_quality_preserved']
    assets = {file: HERE/file for file in ('run.py','focused_serving.py','verify_result.py','cache-build.json','visit-retention.native')}
    assets['cache_control.py'] = BASE/'focused_serving.py'
    assets['qualified-solo.json'] = previous
    assert collector.sha(assets['cache_control.py']) == read(SHORT/'c1-q8-router/files.json')['cache_control.py']
    collector.reconcile_lane(HERE, assets, 'c1-trace', 'c4-error')
    path = HERE/'c1-trace.json'
    if not path.exists() or read(path)['phase'] != 'complete' or (HERE/'http-verification.json').exists():
        return
    job = read(HERE/'job.json')
    rows = collector.guest_rows(job['output'], ('http-verification', 'c4-error'))
    if 'c4-error' in rows:
        raise RuntimeError(rows['c4-error']['error'])
    if 'http-verification' in rows:
        verified = rows['http-verification']
        assert verified['package_sha256'] == job['package_sha256'] and len(verified['raw_http']) == 16
        if collector.sha(path) != verified['report_sha256']:
            with tempfile.TemporaryDirectory(dir=HERE) as temp:
                original = Path(temp)/path.name
                subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+path.name,str(original)],
                               timeout=90,check=True)
                assert collector.sha(original) == verified['report_sha256'] and read(original) == read(path)
                original.replace(path)
        verified['local_report_sha256'] = collector.sha(path)
        collector.save(HERE, 'http-verification', verified)


if __name__ == '__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
