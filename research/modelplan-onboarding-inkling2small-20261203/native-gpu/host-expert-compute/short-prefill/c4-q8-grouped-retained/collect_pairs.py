"""Fetch only completed crossovers and verify their original client files independently."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_pair import inspect

HERE=Path(__file__).resolve().parent
GUEST=r"""
import json,os,pathlib,sys,tarfile,tempfile
p=pathlib.Path(sys.argv[1]); r=p/sys.argv[2]
if not r.exists(): print("[]"); sys.exit(0)
raw=r.read_bytes(); report=json.loads(raw)
known=set(sys.argv[3:]); result=[]
for before,after in report["timed_pairs"]:
    trial=report.get("trials",{}).get(after,{})
    if trial.get("phase")!="complete" or after in known: continue
    prefix=before+"-to-"+after; name="verified-input-"+before+"-"+after+".tar.gz"
    with tempfile.NamedTemporaryFile(dir=p,delete=False) as tmp:
        with tarfile.open(fileobj=tmp,mode="w:gz") as t:
            import io
            meta=tarfile.TarInfo("report.json");meta.size=len(raw);t.addfile(meta,io.BytesIO(raw))
            for i,v in enumerate(trial["rounds"],2):
                folder=pathlib.Path(prefix)/("projection-%d-%s"%(i,v["arm"]))
                for f in ("http-result.json","http-workload.json","turns.jsonl"):
                    t.add(p/report["directory"]/folder/f,arcname=str(folder/f))
    os.replace(tmp.name,p/name);result.append([before,after,name])
print(json.dumps(result))
"""


def main(directory, report_name):
    out=json.loads((directory/"job.json").read_bytes())["output"]
    known=[json.loads(p.read_bytes())["pair"][1] for p in directory.glob("*-verified.json")
           if "pair" in json.loads(p.read_bytes())]
    response=subprocess.check_output(["instabox","exec","rtx6000","--timeout","30","--",
                                      "python3","-c",GUEST,out,report_name,*known],text=True,timeout=45)
    for before,after,name in json.loads(response):
        archive=directory/name
        subprocess.run(["instabox","pull","rtx6000",out+"/"+name,str(archive)],check=True,timeout=75)
        report=inspect(archive,before,after,directory)
        with tempfile.NamedTemporaryFile("w",dir=directory,delete=False) as file:
            json.dump(report,file,indent=2);file.write("\n")
        os.replace(file.name,directory/f"{before}-{after}-verified.json")
        print(before,after,report["paired_late_gain_percent"],report["measured_quality_preserved"])


if __name__=="__main__":
    directory, report_name = (HERE, "c4-grouped-retained.json") if len(sys.argv)==1 else (Path(sys.argv[1]), sys.argv[2])
    with (directory/"collect-pairs.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        main(directory, report_name)
