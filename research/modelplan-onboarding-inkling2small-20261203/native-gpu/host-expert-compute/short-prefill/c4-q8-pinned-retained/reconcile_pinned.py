"""Submit the pinned retained-fill trial on the sponsored GPU after its native and CPU checks."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-transfer"))
from reconcile_transfer import main

if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        proof = json.loads((HERE/"protocol-check.json").read_bytes())
        assert proof["negative_cases"]==5 and proof["late_full_width_grants"]==120
        main(HERE,HERE,HERE/"heldout_http.py")
