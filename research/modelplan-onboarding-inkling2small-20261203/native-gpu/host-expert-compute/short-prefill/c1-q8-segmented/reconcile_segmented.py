"""Submit the paired singleton copy trial after the qualified solo profile has returned."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c1-q8-trace"))
from reconcile_trace import main

if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main(HERE, graded=True)
