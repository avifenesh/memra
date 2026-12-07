"""Run the vector-width experiment under the existing sponsored GPU lease."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import traceback
from gather_bench import measure

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

def sha(path):
    with path.open('rb') as handle: return file_digest(handle,'sha256').hexdigest()

def save(root,name,data):
    tmp=root/(name+'.pending');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(root/(name+'.json'))

def main(identity,out):
    assert sha(HERE/'files.json')==identity
    files=json.loads((HERE/'files.json').read_bytes());assert all(sha(HERE/k)==v for k,v in files.items())
    control=json.loads((HERE/'cpu-control.json').read_bytes());assert control['preflight']['exact_guard_cases']==14
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    assert gpu.startswith('NVIDIA RTX PRO 6000 Blackwell Server Edition,')
    save(out,'vector-report',dict(phase='measuring',package_sha256=identity,gpu=gpu))
    measured=measure(HERE,ROOT/'engine/memra-verified-host-packs',True,True)
    assert measured['preflight']['avx512f'] and measured['wave_sha256']==control['wave_sha256']
    assert measured['bytes_per_sweep']==control['bytes_per_sweep']
    for rec in measured['measurements'].values():
        assert len(rec['paired_wall_speedups'])==6 and len(rec['records'])==12 and len(rec['worker_ticks'])==4
    save(out,'vector-report',dict(phase='complete',package_sha256=identity,gpu=gpu,native_commit=(HERE/'native.commit').read_text().strip(),**measured))

if __name__=='__main__':
    out=ROOT/'results'/HERE.name;out.mkdir(parents=True,exist_ok=True)
    try:main(sys.argv[1],out)
    except Exception:
        save(out,'vector-error',dict(package_sha256=sys.argv[1],error=traceback.format_exc()));raise
