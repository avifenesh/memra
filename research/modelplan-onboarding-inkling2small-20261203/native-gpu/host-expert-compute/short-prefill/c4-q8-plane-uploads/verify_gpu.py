"""Recompute paired transfer timings from the sponsored operator's raw CUDA-event records."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def verify():
    reppath = HERE / "plane-report.json"
    report = read(reppath)
    job = read(HERE / "job.json")
    fixture = read(HERE / "operator-fixtures.json")
    assert report["phase"] == "complete" and report["package_sha256"] == job["package_sha256"]
    assert sha256((HERE / "files.json").read_bytes()).hexdigest() == job["package_sha256"]
    assert report["checkpoint"] == fixture["checkpoint"] and "RTX PRO 6000 Blackwell Server Edition" in report["before"]
    cases = {}
    for bank in fixture["banks"].values():
        for users in (1, 4):
            name = f"{bank['bits']}bit_C{users}"
            row = report["cases"][name]
            assert row["transferred_bytes"] == bank["bytes"] and len(row["native_output_sha256"]) == 64
            assert row["outputs_checked_per_trial"] == 3 * (4 if users == 1 else 8) * 2304 + users * 8 * 4608
            rounds = {int(k): v for k, v in row["rounds"].items()}
            assert set(rounds) == set(range(1, 17))
            groups = {}
            for part, ix in (("first", range(1, 9)), ("held_back", range(9, 17)), ("all", range(1, 17))):
                arms = sorted(rounds[1])
                assert arms == ["native_bulk", "ordered_bulk", "ordered_overlap", "ordered_serial"]
                gain = {}
                for arm in arms:
                    assert all(set(rounds[i]) == set(arms) for i in ix)
                    if arm == "ordered_overlap":
                        continue
                    differences = [rounds[i][arm]["end_ms"] - rounds[i]["ordered_overlap"]["end_ms"] for i in ix]
                    speed = [rounds[i][arm]["end_ms"] / rounds[i]["ordered_overlap"]["end_ms"] for i in ix]
                    elapsed = median(differences)
                    assert abs(elapsed - row["summary"][part]["paired_gain_ms"][arm]) < 1e-9
                    gain[arm] = dict(paired_median_ms=elapsed, paired_median_speedup=median(speed),
                                     faster_rounds=sum(x > 0 for x in differences), rounds=len(ix))
                assert min(v["paired_median_ms"] for v in gain.values()) > 0
                groups[part] = gain
            cases[name] = dict(transfer_bytes=bank["bytes"], output_words=row["outputs_checked_per_trial"],
                               reference_sha256=row["native_output_sha256"], groups=groups)
    assert set(cases) == set(report["cases"]) and len(cases) == 4
    return dict(report_sha256=sha256(reppath.read_bytes()).hexdigest(), package_sha256=job["package_sha256"],
                checkpoint=report["checkpoint"], cases=cases, cycles=64, timed_variants=256,
                proceed_to_serving=True, scope="Pinned expert copies and selected projections only.")


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
