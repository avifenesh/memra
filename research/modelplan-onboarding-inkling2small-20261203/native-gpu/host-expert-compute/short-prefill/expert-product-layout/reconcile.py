from pathlib import Path
import fcntl
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-scaling"))
from reconcile_scaling import BASE,module

if __name__=="__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        collector=module("product_layout_collector",BASE/"reconcile.py")
        proof=json.loads((HERE/"qualification.json").read_bytes())
        assets={name:HERE/name for name in proof["sources_sha256"]}
        assert all(collector.sha(p)==proof["sources_sha256"][n] for n,p in assets.items())
        collector.reconcile_lane(HERE,assets,"product-report","product-error")
