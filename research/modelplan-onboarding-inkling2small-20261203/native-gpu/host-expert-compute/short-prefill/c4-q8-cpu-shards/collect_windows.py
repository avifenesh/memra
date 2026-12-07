"""Collect only the recorded Q8 CUDA intervals while checking the complete guest trace digest."""

import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile

from expert_windows import analyze

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT))
from launch import cli

EXTRACT = r"""from bisect import bisect_right
import gzip,hashlib,json,sys,tempfile
from pathlib import Path
source,expected,bounds=sys.argv[1:]
bounds=json.loads(bounds);starts=[a for a,b in bounds]
assert all(a<b for a,b in bounds) and all(b<=c for (_,b),(c,_) in zip(bounds,bounds[1:]))
full=hashlib.sha256();part=hashlib.sha256();rows=0;ended=False
with Path(source).open('rb') as input, tempfile.NamedTemporaryFile(dir='/tmp',prefix='memra-expert-window-',suffix='.tsv.gz',delete=False) as target:
 with gzip.GzipFile(fileobj=target,mode='wb',compresslevel=1) as packed:
  for line in input:
   full.update(line);assert not ended
   if line.startswith(b'#'):
    assert line.rstrip()==b'# end\tdropped=0\tmalformed=0'
    ended=True
   else:
    lo,hi=map(int,line.split(b'\t',2)[:2]);i=bisect_right(starts,lo)-1
    if i<0 or lo>=bounds[i][1]:
     assert i+1==len(bounds) or hi<=starts[i+1]
     continue
    assert hi<=bounds[i][1]
    rows+=1
   packed.write(line);part.update(line)
assert ended and full.hexdigest()==expected
print(json.dumps(dict(path=target.name,full=full.hexdigest(),extracted=part.hexdigest(),rows=rows)))
"""


def collect(lane, name, users, expected_windows=None):
    receipt = lane/(name+".json")
    if not receipt.is_file():
        return
    r = json.loads(receipt.read_bytes())
    if r["phase"] != "complete":
        return
    activity = r.get("activity") or r.get("trace",{}).get("activity")
    if not activity:
        return
    job = json.loads((lane/"job.json").read_bytes())
    assert r["package_sha256"] == job["package_sha256"] and r["cache"]=="q8"
    expected_windows = expected_windows or (8 if users==1 else 6)
    assert len(activity["steps"]) == expected_windows
    digest = activity["activity_sha256"]
    output = lane/"expert-windows.json"
    if output.is_file():
        old = json.loads(output.read_bytes())
        if old["source_activity_sha256"]==digest and old["parser_sha256"]==sha256((HERE/"expert_windows.py").read_bytes()).hexdigest():
            return
    bounds = [[w["start_ns"],w["end_ns"]] for w in activity["steps"]]
    raw = lane/"expert-windows.tsv.gz"
    proof = lane/"expert-window-source.json"
    previous = json.loads(proof.read_bytes()) if proof.is_file() else {}
    if not raw.is_file() or previous.get("full") != digest or previous.get("archive_sha256") != sha256(raw.read_bytes()).hexdigest():
        remote_source = Path(job["output"])/r["directory"]/"activity.tsv"
        item = json.loads(cli("exec","--timeout","60","rtx6000","--","/opt/venv/bin/python","-c",EXTRACT,
                          str(remote_source),digest,json.dumps(bounds),timeout=80))
        temp = item.pop("path")
        assert re.fullmatch(r"/tmp/memra-expert-window-[\w-]+\.tsv\.gz",temp) and item["full"] == digest
        try:
            with tempfile.TemporaryDirectory(dir=lane) as folder:
                target = Path(folder)/"activity.gz"
                cli("pull","rtx6000",temp,str(target),timeout=100)
                data = target.read_bytes()
                assert sha256(gzip.decompress(data)).hexdigest() == item["extracted"]
                target.replace(raw)
                proof.write_text(json.dumps(dict(item,archive_sha256=sha256(data).hexdigest()),indent=2)+"\n")
        finally:
            cli("exec","--timeout","8","rtx6000","--","rm","-f","--",temp)
    result = analyze(gzip.decompress(raw.read_bytes()),activity["steps"],users)
    assert result["activity_sha256"] == json.loads(proof.read_bytes())["extracted"]
    result.update(checkpoint=r["checkpoint"],package_sha256=r["package_sha256"],source_activity_sha256=digest,
                  parser_sha256=sha256((HERE/"expert_windows.py").read_bytes()).hexdigest())
    pending=output.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=2)+"\n")
    pending.replace(output)


if __name__ == "__main__":
    with (HERE/"windows.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        collect(SHORT/"c4-q8-projections","c4-cold-router",4)
        collect(SHORT/"c1-q8-trace","c1-trace",1)
