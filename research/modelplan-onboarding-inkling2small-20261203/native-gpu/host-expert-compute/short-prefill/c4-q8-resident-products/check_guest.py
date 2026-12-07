"""Check the composed Layby request path on the sponsor with CUDA hidden."""

from pathlib import Path
import json
import shutil
import subprocess
import tempfile

from plan_trial import HERE, read, sha, write

ASSETS = (
    "run.py",
    "focused_serving.py",
    "heldout_http.py",
    "product_profile.py",
    "winner-control.json",
)


def check():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        files = {s: sha(HERE / s) for s in ASSETS}
        write(stage / "files.json", files)
        pkg = sha(stage / "files.json")
        guest = (
            "/data/workspace/inkling-small/engine/memra-mel-"
            + HERE.name
            + "-"
            + pkg[:16]
        )
        for s in ASSETS:
            shutil.copyfile(HERE / s, stage / s)
        subprocess.run(
            ["instabox", "push", "rtx6000", str(stage) + "/", guest],
            check=True,
            timeout=70,
            stdout=subprocess.DEVNULL,
        )
    data = json.loads(
        subprocess.check_output(
            [
                "instabox",
                "exec",
                "--timeout",
                "45",
                "rtx6000",
                "--",
                "env",
                "CUDA_VISIBLE_DEVICES=",
                "/opt/venv/bin/python",
                guest + "/run.py",
                "--preflight",
                pkg,
            ],
            timeout=60,
            text=True,
        )
    )
    control = read(HERE / "winner-control.json")
    assert data == dict(
        package_sha256=pkg,
        native_commit=control["native_commit"],
        binary_sha256=control["binary_sha256"],
        request_checks=4,
        verified_archived_grants=63,
    )
    write(HERE / "guest-check.json", data)
    print(data)


if __name__ == "__main__":
    check()
