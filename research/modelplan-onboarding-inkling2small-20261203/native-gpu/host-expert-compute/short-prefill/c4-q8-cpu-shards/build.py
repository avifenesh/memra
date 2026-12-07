"""Build the exact CPU expert source and flags of the measured serving executable."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def main(repo, lane, control_path):
    control = json.loads(control_path.read_bytes())
    commit = control["build"]["native_commit"]
    source = subprocess.check_output(["git", "-C", repo, "show",
        f"{commit}:crates/memra-engine/cpu/inkling2_exl3_host.cpp"])
    rust = subprocess.check_output(["git", "-C", repo, "show",
        f"{commit}:crates/memra-engine/build.rs"]).decode()
    flags = ["-O3","-std=c++17","-fPIC","-fopenmp","-mavx512f","-mavx512bw","-mavx512dq",
             "-mavx512vl","-mavx512vnni","-mf16c","-mfma"]
    section = rust.split('let src = "cpu/inkling2_exl3_host.cpp"',1)[1].split('let router',1)[0]
    assert all(f'"{flag}"' in section for flag in flags)
    native, probe = lane/"native.so", lane/"probe.so"
    subprocess.run(["g++",*flags,"-x","c++","-","-shared","-o",native],input=source,check=True)
    subprocess.run(["g++","-std=c++17","-O2","-fPIC","-fopenmp","-shared",lane/"cpu_probe.cpp",
                    "-o",probe],check=True)
    (lane/"build.json").write_text(json.dumps(dict(commit=commit, checkpoint=control["checkpoint"],
        kernel_source_sha256=sha256(source).hexdigest(), flags=flags,
        native_sha256=sha256(native.read_bytes()).hexdigest(), probe_sha256=sha256(probe.read_bytes()).hexdigest(),
        probe_source_sha256=sha256((lane/"cpu_probe.cpp").read_bytes()).hexdigest(),
        compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0]),indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
