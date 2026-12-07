"""Collect the native build, choose a qualified control, and verify the raw serving crossover."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE,module
sys.path.insert(0,str(SHORT/'c4-q8-joint-shortlist'))
from collect_build import collect
from verify_result import verify


def read(path):return json.loads(path.read_bytes())

def sha(path):return sha256(path.read_bytes()).hexdigest()

def select_control(collector):
    setting=HERE/'control-setting.json';report=HERE/'prior-control.json'
    if setting.exists():
        assert read(setting)['control_report_sha256']==sha(report);return
    original=SHORT/'c1-q8-solo-projections';prior=original/'c1-trace.json';receipt=read(original/'original-client-check.json')
    assert receipt['report_sha256']==sha(prior) and receipt['verified_original_turn_files']==16 and min(receipt['paired_speedups'])>1
    combo=SHORT/'c1-q8-segmented-projections';complete=combo/'cumulative.json';segmented=False
    data=prior.read_bytes()
    if complete.exists():
        newer=read(complete)
        assert newer['phase']=='complete' and newer['verified_upload_grants']==1008
        if min(newer['paired_speedups'])>1 and newer['pooled_candidate_tok_s']>receipt['pooled_candidate_tok_s']:
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                off=Path(tmp)/'c1-trace.json';job=read(combo/'job.json')
                subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+off.name,str(off)],check=True,timeout=100)
                assert newer['report_sha256']==sha(off) and read(off)['quality']['measured_quality_preserved']
                data=off.read_bytes();receipt=newer;segmented=True
    tmp=report.with_suffix('.pending');tmp.write_bytes(data);tmp.replace(report)
    collector.save(HERE,'control-setting',dict(segmented=segmented,control_report_sha256=sha(report),control_package=receipt['package_sha256'],
                    pooled_qualified_tok_s=receipt['pooled_candidate_tok_s'],mode='solo_bf16_projections_and_shortlist'))


def run():
    proof=read(HERE/'protocol-check.json');commit=(HERE/'native.commit').read_text().strip();parent=(SHORT/'c1-q8-route-capture/native.commit').read_text().strip()
    assert commit==proof['native_commit'] and all(sha(HERE/n)==v for n,v in proof['assets'].items())
    collect(HERE,'bench-runs/memra-inkling2-small/kv-precision/c1-q8-visit-decay','/home/avifenesh/projects/inference/memra-inkling2-solo-visit-decay',commit,parent,
            ('scattered_host_spans_preserve_all_expert_fields_and_bits','decayed_votes_follow_the_cohort_and_count_duplicate_ranks_once'))
    if not (HERE/'cache-build.json').exists():
        unit=subprocess.check_output(['ssh','linux','systemctl','--user','show','memra-inkling-solo-visit-decay-build','--property=ActiveState','--value'],text=True,timeout=15).strip()
        if unit=='failed':raise RuntimeError('Offline solo visit-decay build failed on Linux')
        return
    assert 'solo_visit_decay_requires_one_decode_grant ... ok' in (HERE/'protocol-tests.log').read_text()
    collector=module('decay_collector',BASE/'reconcile.py');select_control(collector)
    assets={key:HERE/key for key in ('run.py','focused_serving.py','verify_result.py','cache-build.json','visit-retention.native','prior-control.json','control-setting.json')}
    collector.reconcile_lane(HERE,assets,'visit-decay','c4-error')
    job=read(HERE/'job.json')
    if not (HERE/'composition.json').exists():
        deployed=Path(job['output']).parent.parent/'engine'/Path(job['output']).name
        check=['instabox','exec','--timeout','45','rtx6000','--','/opt/venv/bin/python','-c',
               (HERE/'check_deployed.py').read_text(),str(deployed),job['package_sha256']]
        result=json.loads(subprocess.check_output(check,text=True,timeout=70))
        assert result['package_sha256']==job['package_sha256'] and result['requests_checked']==8
        collector.save(HERE,'composition',result)
    receipt=HERE/'visit-decay.json';target=HERE/'original-client-check.json'
    if not receipt.exists() or read(receipt)['phase']!='complete' or target.exists():return
    archive=HERE/'verified-client-records.tar.gz'
    if not archive.exists():
        source=module('solo_http_export',SHORT/'c1-q8-combined/collect_http.py')
        subprocess.run(['instabox','exec','--timeout','30','rtx6000','--','/opt/venv/bin/python','-c',source.GUEST,job['output'],job['package_sha256']],check=True,timeout=55)
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            tmp=Path(d)/archive.name;subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+archive.name,str(tmp)],timeout=85,check=True); tmp.replace(archive)
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        root=Path(d)
        with tarfile.open(archive) as bundle:
            assert len(bundle.getmembers())==49 and all(m.isfile() for m in bundle.getmembers());bundle.extractall(root,filter='data')
        result=verify(root);assert read(receipt)==dict(phase='complete',**result) and result['package_sha256']==job['package_sha256']
        (root/'c1-trace.json').replace(HERE/'c1-trace.json');collector.save(HERE,'original-client-check',dict(archive_sha256=sha(archive),**result))

if __name__=='__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit(0)
        run()
