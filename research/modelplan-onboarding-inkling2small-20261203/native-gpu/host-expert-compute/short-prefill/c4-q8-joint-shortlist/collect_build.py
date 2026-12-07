"""Verify the combined joint-attention, visit-scoring and shortlist CPU build."""
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
REMOTE="bench-runs/memra-inkling2-small/kv-precision/c4-q8-joint-shortlist"
WORK="/home/avifenesh/projects/inference/memra-inkling2-joint-shortlist"
COMMIT="5b2bf03e65f136cbbe2658dee595cf419ff0b8f0"
PARENT="42d092f804ea8bce82c9991f534b95976b72cb81"


def sha(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def collect():
    if (HERE/"cache-build.json").exists():return
    check=subprocess.run(["ssh","-o","ConnectTimeout=5","linux","test","-s",REMOTE+"/SHA256SUMS"],timeout=12)
    if check.returncode==1:return
    check.check_returncode()
    source=subprocess.check_output(["ssh","linux",f"cd {WORK} && git rev-parse HEAD && git diff {PARENT} HEAD | sha256sum"],text=True).splitlines()
    assert source[0]==COMMIT and source[1].split()[0]==sha(HERE/"native.patch")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest=Path(tmp)
        names=("SHA256SUMS","visit-retention.native","native.patch","build.log","engine-tests.log","protocol-tests.log")
        subprocess.run(["rsync","-a",*[f"linux:{REMOTE}/{n}" for n in names],str(dest)],check=True,timeout=90)
        digests={line.split()[1]:line.split()[0] for line in (dest/"SHA256SUMS").read_text().splitlines()}
        assert set(digests)==set(names[1:]) and all(sha(dest/n)==digests[n] for n in names[1:])
        assert sha(dest/"native.patch")==sha(HERE/"native.patch")
        summaries={}
        for kind in ("engine","protocol"):
            text=(dest/f"{kind}-tests.log").read_text()
            result=re.search(r"^test result: ok\. ([1-9]\d*) passed; 0 failed;[^\n]+",text,re.M)
            assert result
            summaries[kind]=result.group(0)
        tests=(dest/"protocol-tests.log").read_text()
        assert all(re.search(r"test .*"+n+r" \.\.\. ok",tests) for n in (
            "joint_expert_transfers_require_an_explicit_schedule","joint_product_modes_match_explicit_wave_settings",
            "router_shortlist_defaults_and_overrides"))
        for n in names:(dest/n).replace(HERE/n)
        proof=dict(native_commit=COMMIT,parent_commit=PARENT,binary_sha256=digests["visit-retention.native"],digests=digests,tests=summaries,
                   build_host="Linux CPU, offline CUDA compilation for sm_120a")
        pending=HERE/"cache-build.pending";pending.write_text(json.dumps(proof,indent=2)+"\n");pending.replace(HERE/"cache-build.json")


if __name__=="__main__":
    with (HERE/"collect.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        collect()
