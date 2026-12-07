"""Reproduce the paired CUDA accounting from original driver activity after the job exits."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
from gate_trace import compare_windows


def collect_trace(here, report):
    short = here.parent
    sys.path.insert(0, str(short / 'c4-q8-cpu-shards'))
    from collect_windows import EXTRACT, cli
    full = report['activity']['activity_sha256']
    proof_path = here/'gpu-interval-verification.json'
    if proof_path.is_file() and json.loads(proof_path.read_bytes())['full'] == full:
        return
    job = json.loads((here/'job.json').read_bytes())
    assert job['package_sha256'] == report['package_sha256']
    steps = report['activity']['steps']
    bounds = sorted((s['start_ns'],s['end_ns']) for s in steps)
    assert len(bounds) == 4 and all(left[1] <= right[0] for left,right in zip(bounds,bounds[1:]))
    path = Path(job['output']) / report['directory'] / 'activity.tsv'
    meta = json.loads(cli('exec','--timeout','60','rtx6000','--','/opt/venv/bin/python','-c',
                          EXTRACT,str(path),full,json.dumps(bounds),timeout=80))
    guest_file = meta.pop('path')
    assert meta['full'] == full and re.fullmatch(r'/tmp/memra-expert-window-[\w-]+\.tsv\.gz',guest_file)
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        local = Path(tmp)/'gpu-intervals.tsv.gz'
        try:
            cli('pull','rtx6000',guest_file,str(local),timeout=100)
        finally:
            cli('exec','--timeout','12','rtx6000','--','rm','-f',guest_file,timeout=20)
        geometry = json.loads((short/'c4-q8-plane-uploads/plane-geometry.json').read_bytes())
        prices = []
        for pos in (34,36):
            a,b = [s for s in steps if s['position'] == pos]
            assert [a['arm'], b['arm']] == ['grouped', 'early_gate']
            prices.append(compare_windows(local, meta['extracted'], a,b,geometry))
        assert prices == report['gate_activity']
        meta['archive_sha256'] = sha256(local.read_bytes()).hexdigest()
        local.replace(here/local.name)
        pending = Path(tmp)/proof_path.name
        pending.write_text(json.dumps(dict(meta, windows=prices, package_sha256=job['package_sha256']),indent=2)+'\n')
        pending.replace(proof_path)
