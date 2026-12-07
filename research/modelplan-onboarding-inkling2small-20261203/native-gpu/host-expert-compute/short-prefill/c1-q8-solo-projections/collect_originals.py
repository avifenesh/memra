"""Preserve the solo client's original timestamps and reproduce the verified projection result locally."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-scaling"))
from reconcile_scaling import module
from verify_result import verify


def read(path):
    return json.loads(path.read_bytes())


def run():
    final = HERE / "original-client-check.json"
    receipt = HERE / "http-verification.json"
    if final.exists() or not receipt.exists():
        return
    job = read(HERE / "job.json")
    remote = read(receipt)
    assert job["package_sha256"] == remote["package_sha256"]
    archive = HERE / "verified-client-records.tar.gz"
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        root = Path(temp)
        if not archive.exists():
            exporter = module("solo_archive_exporter", HERE.parent / "c1-q8-combined/collect_http.py")
            subprocess.run(["instabox","exec","--timeout","30","rtx6000","--","python3","-c",exporter.GUEST,
                            job["output"],job["package_sha256"]], timeout=60, check=True)
            tmp = root / archive.name
            subprocess.run(["instabox","pull","rtx6000",job["output"]+"/"+archive.name,str(tmp)], timeout=75, check=True)
            tmp.replace(archive)
        with tarfile.open(archive) as input_file:
            members = input_file.getmembers()
            assert len(members) == len({entry.name for entry in members}) == 49 and all(entry.isfile() for entry in members)
            input_file.extractall(root, filter="data")
        calculated = verify(root)
        assert all(remote[k] == v for k, v in calculated.items())
        assert calculated["report_sha256"] == sha256((HERE / "c1-trace.json").read_bytes()).hexdigest()
        report = read(root / "c1-trace.json")
        n = 0
        for i, rnd in enumerate(report["rounds"]):
            for case in rnd["cases"]:
                folder = root / report["directory"] / f"{i}-{rnd['arm']}-{case['case']}"
                user = read(folder / "http-result.json")["users"][case["case"]]
                turns = [json.loads(line) for line in (folder/"turns.jsonl").read_text().splitlines()]
                (turn,) = [t for t in turns if "session" in t]
                assert turn["session"] == case["case"] and turn["client_output_ids"] == user["ids"]
                assert turn["client_arrivals_s"] == user["client_arrivals_s"] and turn["ttft"] == user["ttft_s"]
                n += 1
        assert n == 16
        tmp = root / final.name
        tmp.write_text(json.dumps(dict(verified_original_turn_files=n, archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                                       **calculated), indent=2) + "\n")
        tmp.replace(final)


if __name__ == "__main__":
    run()
