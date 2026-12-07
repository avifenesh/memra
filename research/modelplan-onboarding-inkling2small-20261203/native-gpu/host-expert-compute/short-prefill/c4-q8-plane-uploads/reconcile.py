"""Submit the sealed independent operator or collect its RTX receipt."""
import fcntl
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    collector=module("plane_collector", BASE/"reconcile.py")
    proof=json.loads((HERE/"build.json").read_bytes())
    assets={name:HERE/name for name in proof["sources_sha256"]}
    for name,path in assets.items():
        assert collector.sha(path)==proof["sources_sha256"][name]
    assert proof["sources_sha256"]["exl3_mcg.cu"]=="7514b7e753912f37dd5191bc17bdbf243d30ce6e551d85b00af6c7a6698bb712"
    fixture=json.loads((HERE/"operator-fixtures.json").read_bytes())
    assert fixture["fields_manifest_sha256"]==json.loads((HERE/"pack-repeat.json").read_bytes())["manifest_sha256"]
    for name,bank in fixture["banks"].items():
        assert collector.sha(HERE/name)==bank["sha256"] and len(bank["fields"])==36
        assets[name]=HERE/name
    collector.reconcile_lane(HERE,assets,"plane-report","plane-error")


if __name__=="__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
