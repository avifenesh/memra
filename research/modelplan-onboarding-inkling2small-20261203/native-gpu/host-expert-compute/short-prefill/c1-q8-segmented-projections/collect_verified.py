"""Reproduce the segmented/projection crossover from original client turns and exact CUDA windows."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import module

sys.path.insert(0, str(SHORT / "c4-q8-cpu-shards"))
from collect_windows import collect


def read(path):
    return json.loads(path.read_bytes())


def run():
    ref = HERE / "cumulative.json"
    source = read(ref)
    job = read(HERE / "job.json")
    assert (
        source["phase"] == "complete"
        and source["package_sha256"] == job["package_sha256"]
    )
    confirm = HERE / "original-client-check.json"
    if not confirm.exists():
        archive = HERE / "verified-client-records.tar.gz"
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            if not archive.is_file():
                export = module(
                    "cumulative_exporter", SHORT / "c1-q8-combined/collect_http.py"
                )
                subprocess.run(
                    [
                        "instabox",
                        "exec",
                        "--timeout",
                        "30",
                        "rtx6000",
                        "--",
                        "/opt/venv/bin/python",
                        "-c",
                        export.GUEST,
                        job["output"],
                        job["package_sha256"],
                    ],
                    check=True,
                    timeout=55,
                )
                staged = root / archive.name
                subprocess.run(
                    [
                        "instabox",
                        "pull",
                        "rtx6000",
                        job["output"] + "/" + archive.name,
                        str(staged),
                    ],
                    check=True,
                    timeout=85,
                )
                staged.replace(archive)
            with tarfile.open(archive) as bundle:
                assert len(bundle.getmembers()) == 49 and all(
                    m.isfile() for m in bundle.getmembers()
                )
                bundle.extractall(root, filter="data")
            check = module(
                "solo_projection_grades",
                SHORT / "c1-q8-solo-projections/verify_result.py",
            ).verify(root)
            assert all(check[k] == v for k, v in source.items() if k in check) and set(
                check
            ) <= set(source)
            report = read(root / "c1-trace.json")
            n = 0
            for i, r in enumerate(report["rounds"]):
                for c in r["cases"]:
                    name = c["case"]
                    d = root / report["directory"] / f"{i}-{r['arm']}-{name}"
                    u = read(d / "http-result.json")["users"][name]
                    (turn,) = [
                        t
                        for t in (
                            json.loads(l)
                            for l in (d / "turns.jsonl").read_text().splitlines()
                        )
                        if "session" in t
                    ]
                    assert (
                        turn["session"] == name
                        and turn["client_arrivals_s"] == u["client_arrivals_s"]
                        and turn["client_output_ids"] == u["ids"]
                        and turn["ttft"] == u["ttft_s"]
                    )
                    n += 1
            assert n == 16
            assert (
                module("cumulative_driver", HERE / "run.py").verify_uploads(
                    report, read(SHORT / "c1-q8-combined/c1-trace.json")
                )
                == source["verified_upload_grants"]
                == 1008
            )
            assert (
                report["quality"]["measured_quality_preserved"]
                and len(report["quality"]["heads"]) == 28
                and report["quality"]["exact_uncertain_heads"] == 10
            )
            pending = confirm.with_suffix(".pending")
            pending.write_text(
                json.dumps(
                    dict(
                        verified_original_turn_files=n,
                        archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                        **source,
                    ),
                    indent=2,
                )
                + "\n"
            )
            (root / "c1-trace.json").replace(HERE / "c1-trace.json")
            pending.replace(confirm)
    collect(HERE, "c1-trace", 1, 8)


if __name__ == "__main__":
    run()
