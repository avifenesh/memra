"""Reconstruct the joint router and retention crossover from the original sponsored CUDA intervals."""
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-cpu-shards"))
from collect_windows import EXTRACT,cli
from expert_windows import duration,events,merged


def main():
    report_path=HERE/"c4-joint-shortlist.json"
    if not report_path.exists():return
    report=json.loads(report_path.read_bytes())
    if report["phase"]!="complete" or "activity" not in report:return
    activity=report["activity"]
    job=json.loads((HERE/"job.json").read_bytes())
    assert report["package_sha256"]==job["package_sha256"]
    bounds=[(s["start_ns"],s["end_ns"]) for s in activity["steps"]]
    dest=HERE/"c4-timed-windows.tsv.gz"
    proof=HERE/"c4-timed-windows-source.json"
    full=activity["activity_sha256"]
    verified=HERE/"c4-activity-verified.json"
    if verified.exists() and json.loads(verified.read_bytes())["trace_sha256"]==full:return
    if not proof.exists() or not dest.exists() or json.loads(proof.read_bytes())["full"]!=full:
        guest=Path(job["output"])/report["directory"]/"activity.tsv"
        source=json.loads(cli("exec","--timeout","60","rtx6000","--","/opt/venv/bin/python","-c",
            EXTRACT,str(guest),full,json.dumps(bounds),timeout=80))
        location=source.pop("path")
        assert source["full"]==full and re.fullmatch(r"/tmp/memra-expert-window-[\w-]+\.tsv\.gz",location)
        try:
            with tempfile.TemporaryDirectory(dir=HERE) as temp:
                local=Path(temp)/"windows.gz"
                cli("pull","rtx6000",location,str(local),timeout=100)
                assert hashlib.sha256(gzip.decompress(local.read_bytes())).hexdigest()==source["extracted"]
                source["archive_sha256"]=hashlib.sha256(local.read_bytes()).hexdigest()
                local.replace(dest)
                proof.write_text(json.dumps(source,indent=2)+"\n")
        finally:cli("exec","--timeout","8","rtx6000","--","rm","-f","--",location)
    source=json.loads(proof.read_bytes()); packed=dest.read_bytes(); raw=gzip.decompress(packed)
    assert source["archive_sha256"]==hashlib.sha256(packed).hexdigest() and source["extracted"]==hashlib.sha256(raw).hexdigest()
    gpu=events(raw)
    family=("ink2g_attn_scores_kernel","ink2g_attn_fold_kernel","ragged_q8_scores","ragged_q8_fold")
    rows=[]
    for s,priced in zip(activity["steps"],report["router_and_attention"],strict=True):
        data=[r for r in gpu if s["start_ns"]<=r[0]<s["end_ns"]]; assert all(r[1]<=s["end_ns"] for r in data)
        calls=[sum(tag in r[-1] for r in data) for tag in family]
        joint=s["counters"].get("joint_q8_layers",0)
        assert calls==[(48-joint)*4,(48-joint)*4,joint,joint]
        attention=sum(r[1]-r[0] for r in data if any(tag in r[-1] for tag in family))/1e6
        kernel=duration(merged([(r[0],r[1]) for r in data if r[-1]!="memcpy"]))/1e6
        h2d_bytes=sum(r[4] for r in data if r[3]==1 and r[-1]=="memcpy")
        assert abs(attention-priced["attention_ms"])<1e-5 and abs(kernel-priced["kernel_ms"])<1e-5 and h2d_bytes==s["h2d_bytes"]
        router_symbols=("ink2g_route_kernel","inkling_router_topk")
        router_calls=[sum(tag in r[-1] for r in data) for tag in router_symbols]
        assert router_calls==([48,0] if s["arm"]=="joint" else [0,48])
        router_ms=sum(r[1]-r[0] for r in data if any(tag in r[-1] for tag in router_symbols))/1e6
        assert abs(router_ms-priced["router_ms"])<1e-5
        rows.append(dict(arm=s["arm"],position=s["position"],attention_calls=sum(calls),router_calls=router_calls,
                         router_ms=router_ms,attention_ms=attention,kernel_ms=kernel,h2d_bytes=h2d_bytes))
    assert len(rows)==6 and {r["position"] for r in rows}=={34,36}
    verified.write_text(json.dumps(dict(report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        trace_sha256=full,extracted_rows=source["rows"],windows=rows),indent=2)+"\n")


if __name__=="__main__":
    with (HERE/"activity-verify.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        main()
