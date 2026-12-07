"""Stage or retrieve the occupied attention trial under the sponsored GPU lease."""

import fcntl
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module
from protocol import validation


def main():
    collector = module("occupied_q8_collector", BASE / "reconcile.py")
    context_path = SHORT / "c4-q8-registered-resident/occupied-context.json"
    context = json.loads(context_path.read_bytes())
    control = SHORT / "c4-q8-joint-resident"
    attn = SHORT / "ragged-attention"
    kv = SHORT / "kv-c4-k8v5/kv-serving.json"
    ready = json.loads(kv.read_bytes())["arms"]["q8"]["ready"]
    image = json.loads((HERE / "image-proof.json").read_bytes())
    build = json.loads((control / "cache-build.json").read_bytes())
    assert (
        image["hashes"]["qualified_native"]
        == build["binary_sha256"]
        == collector.sha(control / "visit-retention.native")
    )
    assert image["hashes"]["operator"] == collector.sha(
        attn / "attention.so"
    ) and image["hashes"]["compiler"] == collector.sha(attn / "serving/compiler.py")
    original = json.loads((attn / "files.json").read_bytes())
    assert all(
        collector.sha(attn / key) == original[key]
        for key in ("captured.npz", "run.py", "attention.so")
    )
    config = dict(
        checkpoint=context["checkpoint"],
        qualified_native_commit=build["native_commit"],
        qualified_binary_sha256=build["binary_sha256"],
        capture_sha256=original["captured.npz"],
        measure_sha256=original["run.py"],
        ring_bytes=ready["window_kv_bytes"],
        score_workspace_bytes=ready["attention_workspace_bytes"],
        protocol=validation(context, ready["window_kv_bytes"]),
    )
    config_path = HERE / "operator-config.json"
    encoded = json.dumps(config, indent=2) + "\n"
    if config_path.exists():
        assert config_path.read_text() == encoded
    else:
        config_path.write_text(encoded)
    assets = {
        k: HERE / k
        for k in ("run.py", "protocol.py", "operator-config.json", "image-proof.json")
    }
    assets.update(
        {
            "operator_fixture.py": attn / "run.py",
            "captured.npz": attn / "captured.npz",
            "attention.so": attn / "attention.so",
            "occupied-context.json": context_path,
        }
    )
    collector.reconcile_lane(
        HERE, assets, "occupied-attention", "occupied-attention-error"
    )


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        main()
