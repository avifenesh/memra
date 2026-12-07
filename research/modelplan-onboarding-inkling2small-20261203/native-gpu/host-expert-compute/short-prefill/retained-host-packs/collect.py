"""Collect complete CPU runs, verify their route totals and launch the matched scatter test."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REMOTE = "/home/avifenesh/bench-runs/memra-inkling2-small/kv-precision/retained-host-packs"
COHORTS = ("synchronous", "staggered")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(path, routes, scattered):
    results = read(path)
    case = routes["cases"][results["case"]]
    assert results["checkpoint"] == routes["checkpoint"] and results["routes_sha256"] == sha(HERE / "routes.json")
    assert results["physical"]["distinct_source_bytes"] == case["distinct_bytes"]
    assert results["physical"]["verified_source_experts"] == 95
    checks = results["validation"]
    assert all(row["byte_exact_verification"] and row["full_grants"] == 63 for row in checks)
    arms = ["grouped", "dynamic", "arena_individual", "arena_scatter"] if scattered else ["grouped", "8GiB_second_visit_lru", "16GiB_first_visit_lru"]
    if scattered:
        assert results["harness_sha256"] == sha(HERE / "bench_packs.py")
        assert results["driver_sha256"] == sha(HERE / "bench_scatter.py")
        assert [r["arm"] for r in checks] == arms[-2:]
        cuda_independent = (HERE / "scatter/SHA256SUMS").read_text().splitlines()
        assert any(line.split() == [results["scatter_library_sha256"], "target/release/libinkling_retained_pack_scatter.so"] for line in cuda_independent)
    else:
        assert [r["policy"] for r in checks] == arms
    rows = results["rounds"]
    label = "arm" if scattered else "policy"
    assert [r[label] for r in rows] == arms + arms[::-1] + arms[::-1] + arms
    for row in rows + checks:
        counts = row["late"]
        reused = counts.get("reused", 0)
        expected = case["late_expected_reuse_bytes"].get(row["policy"], 0)
        if "arena" in row:
            assert row["arena"]["bytes"] <= 8 << 30 and row["arena"]["setup_ms"] > 0
            expected = row["arena"]["expected_reuse_bytes"]
        assert reused == expected
        assert counts["copied"] + reused == case["late_bytes"] and row["late_grants"] == 30
        assert row["late_mean_ms"] == counts["wall_ns"] / 30e6
    summaries = {}
    width = len(arms)
    brackets = [rows[n:n+width] for n in range(0, len(rows), width)]
    for arm in arms:
        selected = [r for r in rows if r[label] == arm]
        paired = []
        for trio in brackets:
            left = next(r for r in trio if r[label] == arms[0])
            right = next(r for r in trio if r[label] == arm)
            paired.append(left["late_mean_ms"] - right["late_mean_ms"])
        summaries[arm] = dict(mean_ms_per_grant=[v["late_mean_ms"] for v in selected], paired_ms_saved=paired,
                              median_saved_ms=median(paired), median_worker_calls_per_grant=median(v["late"]["worker_calls"]/30 for v in selected),
                              median_minor_faults_per_grant=median(v["late"].get("minor_faults", 0)/30 for v in selected),
                              median_process_cpu_ms=median(v["late"]["process_cpu_ns"]/30e6 for v in selected),
                              median_major_faults_per_grant=median(v["late"].get("major_faults", 0)/30 for v in selected))
    return summaries


def collect(directory, remote, scattered=False):
    summary = directory / "summary.json"
    if summary.exists():
        return True
    available = subprocess.run(["ssh", "-o", "ConnectTimeout=5", "linux", "test", "-s", remote + "/SHA256SUMS"], timeout=12)
    if available.returncode == 1:
        return False
    available.check_returncode()
    directory.mkdir(exist_ok=True)
    routes = read(HERE / "routes.json")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        tmp = Path(temp)
        names = ("SHA256SUMS", *(name + ".json" for name in COHORTS))
        subprocess.run(["rsync", "-a", *["linux:" + remote + "/" + n for n in names], str(tmp)], check=True, timeout=30)
        hashes = {line.split()[1]: line.split()[0] for line in (tmp / "SHA256SUMS").read_text().splitlines()}
        for name in names[1:]:
            assert sha(tmp / name) == hashes[name] and read(tmp / name)["case"] == name.removesuffix(".json")
        if scattered:
            for name in ("bench_packs.py", "bench_scatter.py", "arena.py", "run_scatter.sh"):
                assert hashes[name] == sha(HERE / name)
        else:
            assert hashes["routes.json"] == sha(HERE / "routes.json")
            assert hashes["bench_packs.py"] == (HERE / "baseline-driver.sha256").read_text().strip()
        paired = {name: verify(tmp / (name + ".json"), routes, scattered) for name in COHORTS}
        out = dict(checkpoint=routes["checkpoint"], source_sha256=hashes, paired=paired,
                   scope="Late CPU preparation time across grants 34–63. Four paired orderings per cohort. "
                         "Each source has the actual checkpoint tensor geometry and private physical memory. "
                         "The development host uses ordinary RAM. Serving needs a sponsored measurement.")
        for n in names:
            (tmp / n).replace(directory / n)
        (tmp / "summary").write_text(json.dumps(out, indent=2) + "\n")
        (tmp / "summary").replace(summary)
    return True


def main():
    if not collect(HERE / "baseline", REMOTE):
        return
    remote = REMOTE + "/paired-scatter"
    if collect(HERE / "paired-scatter", remote, scattered=True):
        return
    unit = "memra-inkling-retained-pack-scatter"
    status = subprocess.run(["ssh", "linux", "systemctl", "--user", "show", unit, "--property=ActiveState",
                             "--property=Result", "--property=LoadState"], text=True, capture_output=True, timeout=12)
    fields = dict(line.split("=", 1) for line in status.stdout.splitlines())
    if fields.get("LoadState") != "not-found":
        status.check_returncode()
    if fields.get("LoadState") == "not-found":
        subprocess.run(["ssh", "linux", "systemd-run", "--user", "--unit=" + unit,
                        "/bin/bash", remote + "/run_scatter.sh"], check=True, timeout=20)
    elif fields.get("ActiveState") == "failed":
        raise RuntimeError("CPU scatter run failed, inspect its Linux cohort log and service journal")


if __name__ == "__main__":
    with (HERE / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
