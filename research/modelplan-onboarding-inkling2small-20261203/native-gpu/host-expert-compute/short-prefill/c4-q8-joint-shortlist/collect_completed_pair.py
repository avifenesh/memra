"""Verify each completed crossover from its original client files while other arms run."""
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from collect_http import HERE, read, verify_rounds, sha

GUEST = '''import io,json,os,pathlib,sys,tarfile,tempfile
root=pathlib.Path(sys.argv[1]);key=sys.argv[3];raw=(root/'c4-joint-shortlist.json').read_bytes();r=json.loads(raw)
assert r['package_sha256']==sys.argv[2] and r['trials'][key]['phase']=='complete'
with tempfile.NamedTemporaryFile(dir=root,delete=False) as file:
 with tarfile.open(fileobj=file,mode='w:gz') as out:
  info=tarfile.TarInfo('report.json');info.size=len(raw);out.addfile(info,io.BytesIO(raw))
  for i,row in enumerate(r['trials'][key]['rounds'],2):
   path=pathlib.Path(key)/f"projection-{i}-{row['arm']}"
   for n in ('http-result.json','http-workload.json','turns.jsonl'):out.add(root/r['directory']/path/n,arcname=str(path/n))
os.replace(file.name,root/sys.argv[4])'''


def collect():
    report_path=HERE/'c4-joint-shortlist.json'
    if not report_path.is_file(): return
    report=read(report_path);job=read(HERE/'job.json');base=read(HERE.parent/'kv-c4-k8v5/kv-serving.json')['arms']['q8'];ids=base['rounds'][0]['generated_ids']
    for arms in report['timed_pairs']:
        key='-to-'.join(arms);receipt=HERE/f'{key}-verified.json';trial=report['trials'].get(key,{})
        if trial.get('phase')!='complete' or receipt.exists():continue
        arch=f'verified-{key}.tar.gz';remote=job['output'];pkg=job['package_sha256']
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            stage=Path(tmp)
            subprocess.run(['instabox','exec','--timeout','30','rtx6000','--','python3','-c',GUEST,remote,pkg,key,arch],check=True,timeout=45)
            subprocess.run(['instabox','pull','rtx6000',remote+'/'+arch,str(stage/arch)],check=True,timeout=60)
            with tarfile.open(stage/arch) as source:
                assert len(set(source.getnames()))==len(source.getnames())==13 and all(m.isfile() for m in source)
                source.extractall(stage,filter='data')
            archived=read(stage/'report.json');assert archived['package_sha256']==pkg and archived['trials'][key]==trial
            rows=verify_rounds(stage,key,trial,arms,ids)
            heads=trial['heads'];ref=base['heads'];assert set(heads)==set(ref) and len(heads)==28
            exact={k for k,v in heads.items() if v['sha256']==ref[k]['sha256'] and v['fp32_exact']};weak={k for k,v in ref.items() if v['control_top_probability']<=.9}
            natural=trial['answer_grades']['cases']==base['answer_grades']['cases'];preserved=len(exact)==28 and natural and all(r['matched_tokens'] for r in rows)
            assert trial['measured_quality_preserved']==preserved
            result=dict(pair=arms,package_sha256=pkg,archive_sha256=sha(stage/arch),partial_report_sha256=sha(stage/'report.json'),raw_http=rows,
                        exact_heads=len(exact),exact_uncertain_heads=len(exact&weak),natural_match=natural,measured_quality_preserved=preserved,
                        natural_correct=trial['answer_grades']['correct'],hosted_correct=trial['answer_grades']['hosted_correct'],
                        paired_gains_percent=[100*(rows[b]['continuation_aggregate_tok_s']/rows[a]['continuation_aggregate_tok_s']-1) for a,b in ((0,1),(3,2))])
            (stage/'receipt').write_text(json.dumps(result,indent=2)+'\n');os.replace(stage/arch,HERE/arch);os.replace(stage/'receipt',receipt)
            print(key,result['paired_gains_percent'],preserved)


if __name__=='__main__':
    with (HERE/'pair.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        collect()
