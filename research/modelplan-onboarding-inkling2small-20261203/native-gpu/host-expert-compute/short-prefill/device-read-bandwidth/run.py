"""Measure sustained coalesced device reads inside the sponsored GPU timing lease."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
RESULTS = Path("/data/workspace/inkling-small/results")


def summarize(text):
    first, *rows = text.splitlines()
    tag, gpu, sms, l2, major, minor = first.split("\t")
    assert tag == "device" and (int(major), int(minor)) == (12, 0)
    raw, arms = [], {}
    for line in rows:
        kind, round_number, size, blocks, ms, checksum = line.split("\t")
        size, blocks, round_number = int(size), int(blocks), int(round_number)
        assert kind == "trial" and (size >> 20) in (768, 1536) and size >= 4 * int(l2)
        assert blocks in (int(sms)*4, int(sms)*8) and float(ms) > 0
        words = size // 4
        assert int(checksum) == (words*(words-1)//2 + words*0xbed43615) % 2**32
        key = f"{size >> 20}MiB-{blocks//int(sms)}blocks_per_SM"
        arm = arms.setdefault(key, {})
        assert round_number not in arm
        arm[round_number] = size / (1e6 * float(ms))
        raw.append(dict(round=round_number, bytes=size, blocks=blocks, event_ms=float(ms), checksum=int(checksum)))
    assert len(arms) == 4 and all(set(arm) == set(range(10)) for arm in arms.values())
    return dict(gpu=gpu, SMs=int(sms), L2_bytes=int(l2), raw=raw,
                median_read_GB_s={k: median(v.values()) for k,v in arms.items()})


def run(identity):
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    manifest = HERE / "files.json"
    assert digest(manifest) == identity
    assert all(digest(HERE / name) == sha for name,sha in json.loads(manifest.read_bytes()).items())
    out = RESULTS / HERE.name
    out.mkdir(exist_ok=True)
    def save(name, data):
        target = out / (name + ".json")
        with tempfile.NamedTemporaryFile("w", dir=out, delete=False) as fp:
            json.dump(dict(data, package_sha256=identity), fp, indent=2)
            fp.write("\n")
        Path(fp.name).replace(target)
    try:
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        flags = ["-O3", "-std=c++17", "-arch=sm_120"]
        query = ["nvidia-smi", "--query-gpu=name,uuid,clocks.max.memory,clocks.current.memory,pstate,power.draw",
                 "--format=csv,noheader,nounits"]
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            binary = Path(tmp) / "probe"
            subprocess.run([nvcc,*flags,HERE/"probe.cu","-o",binary], check=True)
            before = subprocess.check_output(query,text=True).strip()
            measurements = summarize(subprocess.check_output([binary],text=True))
            assert measurements["gpu"] == before.split(",")[0] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            save("device-bandwidth", dict(phase="complete", **measurements, before=before,
                 after=subprocess.check_output(query,text=True).strip(), binary_sha256=digest(binary), flags=flags,
                 compiler=subprocess.check_output([nvcc,"--version"],text=True).strip(),
                 scope="Elapsed CUDA event time for useful sequential reads from arrays larger than L2. "
                       "No model weights, host transfers, or token generation in the timed kernel."))
    except Exception:
        save("device-bandwidth-error", dict(error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    run(sys.argv[1])
