"""Reproduce the guest's solo result from the original per-client records."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from statistics import mean
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'c1-q8-segmented'))
from verify_uploads import digest,read,verify
GUEST='''from pathlib import Path
import os,sys,json,tarfile,tempfile
p=Path(sys.argv[1]); raw=p/'c1-trace.json';report=json.loads(raw.read_bytes());assert report['package_sha256']==sys.argv[2] and report['phase']=='complete'
with tempfile.NamedTemporaryFile(dir=p,delete=False) as tmp:
 with tarfile.open(fileobj=tmp,mode='w:gz') as t:
  t.add(raw,arcname='c1-trace.json')
  for i,round in enumerate(report['rounds']):
   for case in round['cases']:
    folder=Path(report['directory'])/(str(i)+'-'+round['arm']+'-'+case['case'])
    for name in ('http-result.json','turns.jsonl','http-workload.json'):
     f=folder/name;t.add(p/f,arcname=str(f))
os.replace(tmp.name,p/'verified-client-records.tar.gz')
'''

def main():
    job=read(HERE/'job.json');receipt=read(HERE/'combined.json');assert receipt['phase']=='complete' and receipt['package_sha256']==job['package_sha256']
    archive=HERE/'verified-client-records.tar.gz'
    if not archive.exists():
        subprocess.run(['instabox','exec','--timeout','32','rtx6000','--','python3','-c',GUEST,job['output'],job['package_sha256']],check=True,timeout=50)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            target=Path(tmp)/archive.name
            subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+archive.name,str(target)],check=True,timeout=70);target.replace(archive)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        with tarfile.open(archive) as t:
            assert len(t.getmembers())==49 and all(x.isfile() for x in t.getmembers());t.extractall(root,filter='data')
        report=read(root/'c1-trace.json');proof=verify(root,HERE.parent/'c1-q8-router/c1-trace.json');assert all(proof[k]==v for k,v in receipt.items() if k in proof)
        assert receipt.keys()-proof.keys()=={'phase','native_router_calls_per_marker'}
        for i,rnd in enumerate(report['rounds']):
            for case in rnd['cases']:
                path=root/report['directory']/f"{i}-{rnd['arm']}-{case['case']}";row=read(path/'http-result.json')['users'][case['case']]
                turns=[json.loads(l) for l in (path/'turns.jsonl').read_text().splitlines()];turn,=[t for t in turns if 'session' in t]
                assert turn['session']==case['case'] and len(row['ids'])==64
                assert turn['client_arrivals_s']==row['client_arrivals_s'] and turn['client_output_ids']==row['ids'] and turn['ttft']==row['ttft_s']
        update=HERE/'http-verification.pending';update.write_text(json.dumps(dict(verified_original_turn_files=16,archive_sha256=digest(archive),**proof),indent=2)+'\n');update.replace(HERE/'http-verification.json')
        (root/'c1-trace.json').replace(HERE/'c1-trace.json')
        markers=proof['markers'];arms=['fields','segments'];rate=read(HERE.parent/'c4-q8-joint-shortlist/qualified-limits.json')['arms']['joint_shortlist_decay']['host_copy']['registered_host_copy_replay']['rate_GB_s'];budget={}
        for i,arm in enumerate(arms):
            ms=mean(m['kernel_ms'][i] for m in markers);volume=mean(m['device_bytes'][i] for m in markers)
            budget[arm]=dict(kernel_ms=ms,current_serial_kernel_tok_s=1000/ms,kernel_ms_above_40_tok_s=ms-25,marked_mean_total_h2d_bytes=volume,
                             copy_ms_at_measured_registered_rate=volume/rate/1e6,mean_idle_ms=mean(m['idle_ms'][i] for m in markers),
                             mean_device_h2d_calls=mean(m['device_calls'][i] for m in markers))
        target=HERE/'solo-budget.pending';target.write_text(json.dumps(dict(checkpoint=report['checkpoint'],reference_sha256=digest(HERE/'http-verification.json'),registered_rate_GB_s=rate,arms=budget,scope='Four case-position pairs on short solo decode. H2D bytes include nonexpert traffic. The hypothetical copy price uses the measured pinned link rate. Kernel time excludes host submission.'),indent=2)+'\n');target.replace(HERE/'solo-budget.json')

if __name__=='__main__':main()
