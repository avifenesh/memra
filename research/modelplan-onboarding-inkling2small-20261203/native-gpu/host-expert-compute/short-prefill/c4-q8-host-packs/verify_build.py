"""Collect the offline build of retained host pack caching on the cumulative decoder."""

import fcntl
from hashlib import file_digest
import json
import os
import tempfile
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-joint-shortlist"))
from collect_build import collect


if __name__ == "__main__":
    with (HERE / "build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        collect(HERE, "bench-runs/memra-inkling2-small/kv-precision/c4-q8-host-packs",
                "/home/avifenesh/projects/inference/memra-inkling2-host-packs",
                "eb73cbd399d0bea719e0cea2b590274463eb34ea", "4914c93b15ba016d7d9bc5bd39081ef5a33348db",
                ("retained_pack_slots_reproduce_eligible_checkpoint_geometry", "retained_pack_lru_protects_same_group_sources"))
        if not (HERE / "cache-build.json").exists():
            unit = subprocess.check_output(["ssh", "linux", "systemctl", "--user", "show",
                                            "memra-inkling-host-packs-build", "--property=ActiveState", "--value"],
                                           text=True, timeout=12).strip()
            if unit == "failed":
                raise RuntimeError("Host packs offline build failed. Inspect the Linux build and test logs.")

        if (HERE/'cache-build.json').is_file() and not (HERE/'dma-test-build.json').is_file():
            remote='linux:bench-runs/memra-inkling2-small/kv-precision/c4-q8-host-packs/'
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                stage=Path(tmp)
                subprocess.run(['rsync','-a',remote+'host-pack-tests.native',remote+'host-pack-tests.digest',str(stage)],check=True,timeout=75)
                exe=stage/'host-pack-tests.native'
                with exe.open('rb') as f: identity=file_digest(f,'sha256').hexdigest()
                assert identity == (stage/'host-pack-tests.digest').read_text().split()[0]
                test='inkling2_gpu::wave_gather::tests::retained_host_pack_hits_and_eviction_survive_partial_dma'
                assert ('test '+test+' ... ignored') in (HERE/'engine-tests.log').read_text()
                proof=dict(test_binary_sha256=identity,native_commit=json.loads((HERE/'cache-build.json').read_bytes())['native_commit'],test=test)
                (stage/'receipt').write_text(json.dumps(proof,indent=2)+'\n');os.replace(exe,HERE/exe.name);os.replace(stage/'receipt',HERE/'dma-test-build.json')
