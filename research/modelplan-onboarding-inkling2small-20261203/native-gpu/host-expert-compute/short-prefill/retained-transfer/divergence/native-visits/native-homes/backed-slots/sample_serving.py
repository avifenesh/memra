"""Sample native CPU time and RTX counters alongside the fixed-checkpoint Layby run."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def stat(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return dict(group=int(fields[2]), start_ticks=int(fields[19]), state=fields[0],
                cpu_ticks=int(fields[11]) + int(fields[12]), threads=int(fields[17]))


def native_process(load, group):
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if os.getpgid(int(entry.name)) != group:
                continue
            exe = (entry / "cmdline").read_bytes().split(b"\0", 1)[0]
            if Path(os.fsdecode(exe)) == load / "runtime/visit-retention.native":
                return int(entry.name)
        except (ProcessLookupError, FileNotFoundError):
            continue
    return None


def stage(load):
    if not (load / "ready.json").is_file():
        return "host-load" if (load / "host-transfer.json").is_file() else "device-load"
    for tag in ("timed-1", "timed-0", "warm"):
        directory = load / tag
        if (directory / "http-workload.json").is_file():
            if not (directory / "http-result.json").is_file():
                return tag
            return "quality" if tag == "warm" else "after-" + tag
    return "ready"


def parse_dmon(header, row):
    fields = dict(zip(header, row.split(), strict=True))
    if fields["gpu"] != "0":
        raise ValueError("expected a single sponsored GPU")
    keys = {"pwr": "power_w", "sm": "sm_pct", "mem": "memory_activity_pct",
            "rxpci": "pcie_rx_mb_s", "txpci": "pcie_tx_mb_s"}
    return {name: None if fields[key] == "-" else int(fields[key]) for key, name in keys.items()}


def run(job, output, package, *, focused=False, c4_state=None):
    pid_dir = Path.home() / ".instabox/jobs" / job
    group = int((pid_dir / "pid").read_text())
    start = stat(group)["start_ticks"]
    state_path = output / (c4_state or ("focused-serving.json" if focused else "host-budget-long-serving.json"))
    while focused and not state_path.exists():
        if (pid_dir / "exit").exists() or stat(group)["start_ticks"] != start:
            raise RuntimeError("observed job ended before reaching its model load")
        time.sleep(3)
    state = json.loads(state_path.read_bytes())
    assert output.name.endswith(package[:16]) and state["package_sha256"] == package
    if c4_state:
        assert state["concurrency"] == 4
    elif focused:
        assert state["phase"] in ("loading", "warm", "timing") and "split-fields" in state["arms"]
    else:
        assert state["phase"] == "running" and state["output_tokens"] == 64
    stdout = sys.stdout
    print(json.dumps(dict(kind="start", job=job, package=package, ticks_per_s=os.sysconf("SC_CLK_TCK"),
                          sample_source="nvidia-smi dmon -s put -d 1, /proc/<native>/stat")), flush=True)
    pid = None
    header = None
    load = None
    worker_paths = {}
    dmon = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "dmon", "-s", "put", "-d", "1"],
                            stdout=subprocess.PIPE, text=True)
    try:
        for line in dmon.stdout:
            if line.startswith("#"):
                fields = line.lstrip("# ").split()
                if "rxpci" in fields:
                    header = fields
                continue
            if not line.strip():
                continue
            gpu = parse_dmon(header, line)
            try:
                if stat(group)["start_ticks"] != start or (pid_dir / "exit").is_file():
                    break
            except FileNotFoundError:
                break
            if c4_state:
                loads = sorted((p.parent.parent for p in output.glob("*/runtime/cache-format")),
                               key=lambda p: int(p.name.rsplit("-", 1)[1]))
            else:
                loads = sorted(p for p in output.glob("control-77-*" if focused else "host-budget-long-[0-2]-*") if p.is_dir())
            if not loads:
                continue
            if load != loads[-1]:
                load, pid = loads[-1], None
                worker_paths.clear()
            if pid is None:
                pid = native_process(load, group)
            cpu = None
            if pid is not None:
                try:
                    cpu = stat(pid)
                    if cpu["group"] != group:
                        cpu, pid = None, None
                except FileNotFoundError:
                    pid = None
            tag = stage(load)
            extra = {}
            if focused and cpu is not None:
                active = [p.parent.name for p in load.glob("*/http-workload.json") if not (p.parent/"http-result.json").is_file()]
                if len(active) > 1:
                    raise RuntimeError(f"multiple simultaneous benchmark arms: {active}")
                tag = active[0] if active else tag
                root = Path("/proc")/str(pid)
                try:
                    team = {}
                    if len(worker_paths) < 4:
                        worker_paths = {t.name:t for t in (root/"task").iterdir() if (t/"comm").read_text().strip() == "memra-wave-copy"}
                    for tid, task in worker_paths.items():
                        fields = (task/"stat").read_text().rsplit(")",1)[1].split()
                        team[tid] = [int(fields[i]) for i in (19,11,12,7,9)]
                    io = dict(line.split(": ") for line in (root/"io").read_text().splitlines())
                    extra = dict(worker_stat=team, process_read_bytes=int(io["read_bytes"]))
                except FileNotFoundError:
                    worker_paths.clear()
            print(json.dumps(dict(kind="sample", mono_ns=time.monotonic_ns(), epoch_ns=time.time_ns(),
                                  load=load.name, stage=tag, pid=pid, native=cpu, gpu=gpu, **extra,
                                  sampler_cpu_ns=time.process_time_ns()), separators=(",", ":")),
                  file=stdout, flush=True)
        else:
            raise RuntimeError(f"GPU sampling stopped, dmon exit {dmon.wait()}")
    finally:
        dmon.terminate()
        dmon.wait(timeout=5)
    print(json.dumps(dict(kind="end", job=job, epoch_ns=time.time_ns())), flush=True)


if __name__ == "__main__":
    c4 = sys.argv[5] if sys.argv[4:5] == ["--c4"] else None
    if c4 and c4 not in ("kv-serving.json", "c4-retained.json", "c4-cold-experts.json", "c4-cold-router.json", "c4-retention.json"):
        raise ValueError("unknown C4 serving receipt")
    run(sys.argv[1], Path(sys.argv[2]), sys.argv[3], focused=bool(c4) or "--focused" in sys.argv[4:], c4_state=c4)
