"""Run one Memra process through its loopback API and always drain it on exit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from ada_bench import Http

def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("prefix")
    p.add_argument("--port", type=int, default=19051)
    p.add_argument("--tasks", default="live")
    a = p.parse_args()
    addr = f"127.0.0.1:{a.port}"
    a.base, a.alias = "http://"+addr, "qwen4"
    env = dict(os.environ, MEMRA_MODELS=f"qwen4={a.model.resolve()}", MEMRA_ADDR=addr,
               MEMRA_Q4E_SERVE_TRACE="1", MEMRA_COMPAT="openai")
    with open(a.prefix+".log", "x") as log:
        proc = subprocess.Popen([a.binary.resolve()], env=env, stderr=subprocess.STDOUT,
                                stdout=subprocess.PIPE, text=True)
        ready = threading.Event()
        def capture():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if f"listening on http://{addr}" in line:
                    ready.set()
            ready.set()
        reader = threading.Thread(target=capture)
        reader.start()
        try:
            if not ready.wait(300) or proc.poll() is not None:
                raise RuntimeError(f"server failed: see {log.name}")
            a.http = "memra"
            case = json.loads(Path("inputs/cases.json").read_text())[0]
            with open(a.prefix+".cache.jsonl", "x") as cache:
                for salt, hit in (("gate-a", False), ("gate-b", False), ("gate-b", True)):
                    r = Http(a).request(dict(case, name=salt))
                    print(json.dumps(dict(salt=salt, **r)), file=cache, flush=True)
                    if (r["text"].strip() != "7" or r["finish"] != "stop"
                            or r["cached"] is None or (r["cached"] > 0) != hit):
                        raise RuntimeError(f"cache namespace gate failed: {r}")
            subprocess.run([sys.executable, str(Path(__file__).with_name("ada_bench.py")),
                            a.prefix+".jsonl", "--http", "memra", "--base", a.base, "--tasks", a.tasks], check=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join()


if __name__ == "__main__":
    main()
