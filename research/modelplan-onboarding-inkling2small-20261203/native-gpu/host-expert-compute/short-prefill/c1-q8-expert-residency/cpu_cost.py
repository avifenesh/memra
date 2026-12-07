"""Repeat native cache decisions in interleaved order on one Linux CPU, excluding compiler and process startup."""
import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean,median
import subprocess
import tempfile


def sha(path):return sha256(path.read_bytes()).hexdigest()


def prepare(folder):
    from study import load_layouts,frozen_cases
    dest=Path(folder);dest.mkdir(parents=True,exist_ok=True)
    layouts,checkpoint=load_layouts();cases=frozen_cases();host,tiers,_=layouts['stock']
    layout=array('I',(n for layer in host for n in layer));layout.extend(tiers[8]);(dest/'layout.bin').write_bytes(layout.tobytes())
    files={}
    for i,(name,sample) in enumerate(cases.items()):
        path=dest/f'case-{i}.bin';raw=array('H',(x for step in sample['routes'] for row in step for x in row));path.write_bytes(raw.tobytes())
        files[name]=dict(path=path.name,sha256=sha(path))
    (dest/'inputs.json').write_text(json.dumps(dict(checkpoint=checkpoint,layout_sha256=sha(dest/'layout.bin'),cases=files),indent=2)+'\n')


def run(folder):
    root=Path(__file__).resolve().parent; folder=Path(folder);inputs=json.loads((folder/'inputs.json').read_bytes());host=folder/'layout.bin'
    assert sha(host)==inputs['layout_sha256']
    allowed=os.sched_getaffinity(0);core=max(allowed);os.sched_setaffinity(0,{core})
    model=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    modes=('lru','decay');samples=[];expected={}
    with tempfile.TemporaryDirectory() as d:
        exe=Path(d)/'replay';subprocess.run(['rustc','--edition=2024','-C','opt-level=3',str(root/'replay.rs'),'-o',str(exe)],check=True)
        order=[(case,mode) for case in inputs['cases'] for mode in modes]
        for sweep in range(9):
            for case,mode in (order if sweep%2==0 else reversed(order)):
                source=folder/inputs['cases'][case]['path'];assert sha(source)==inputs['cases'][case]['sha256']
                rows=array('Q');rows.frombytes(subprocess.check_output([exe,host,source,mode]));assert len(rows)==63*51
                times=[rows[i+2] for i in range(33*51,len(rows),51)]
                bytes_by_step=[sum(rows[i+3:i+51]) for i in range(33*51,len(rows),51)]
                key=(case,mode);assert expected.setdefault(key,bytes_by_step)==bytes_by_step
                if sweep:samples.append(dict(sweep=sweep,case=case,mode=mode,median_us=median(times)/1000,mean_bytes=mean(bytes_by_step)))
    summary={}
    for mode in modes:
        vals=[x['median_us'] for x in samples if x['mode']==mode]
        summary[mode]=dict(median_grant_us=median(vals),minimum_us=min(vals),maximum_us=max(vals))
    differences=[]
    for case in inputs['cases']:
        for sweep in range(1,9):
            row={r['mode']:r for r in samples if r['case']==case and r['sweep']==sweep};differences.append(row['decay']['median_us']-row['lru']['median_us'])
    return dict(checkpoint=inputs['checkpoint'],input_sha256=sha(folder/'inputs.json'),parser_sha256=sha(root/'replay.rs'),processor=model,pinned_cpu=core,
                retained_slots=426,measured_sweeps=8,summary=summary,median_paired_extra_us=median(differences),samples=samples,
                scope='Single pinned Linux host CPU with the same production Rust slot and scoring methods. Fresh singleton history per case and mode, warm-up excluded and order reversed each sweep. Timers enclose all 48 layers and identical replay byte accounting. PCIe, CUDA and full serving CPU overhead are excluded.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);parser.add_argument('folder');a=parser.parse_args()
    if a.action=='prepare':prepare(a.folder)
    else:print(json.dumps(run(a.folder),indent=2))
