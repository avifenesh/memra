"""Run the original paired upload experiment with shortlist routing active in both arms."""

import importlib.util
import json
from pathlib import Path
import sys
import traceback

from verify_uploads import digest, read, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SEGMENTED = "d42839b081d8cd51f39e7b5e1aa6f594df86109ee03ca6604e2ca51333e27b1d"
SHORTLIST_RESULT = "81d85f8a520627941f991bfd2a02acd7d0bc041bad3cba53920ca2330e444ed6"


def main(package, out):
    assert digest(HERE / "files.json") == package
    for name, expected in read(HERE / "files.json").items():
        assert digest(HERE / name) == expected, name
    parent = HERE.parent / f"memra-mel-c1-q8-segmented-{SEGMENTED[:16]}"
    assert digest(parent / "files.json") == SEGMENTED
    for name, expected in read(parent / "files.json").items():
        assert digest(parent / name) == expected, name
    for name in ("focused_serving.py", "cache_control.py"):
        assert digest(HERE / name) == digest(parent / name)
    reference = HERE / "shortlist-result.json"
    assert digest(reference) == SHORTLIST_RESULT
    spec = importlib.util.spec_from_file_location("segmented_experiment", parent / "run.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    original_overrides = wrapper.overrides

    def with_shortlist_launcher(base, solo, files, candidate, native):
        assert not native
        assets = original_overrides(base, solo, files, candidate, native)
        assert digest(assets["host-budget-launcher"]) == "e3e0a4fac60041a7841558cdd32c6ec32c163ef6a922884f1e6feb4b51d4f30f"
        assets["host-budget-launcher"] = HERE / "host-budget-launcher"
        return assets

    wrapper.overrides = with_shortlist_launcher
    wrapper.HERE = HERE
    wrapper.main(package, out)
    result = verify(out, reference)
    assert result["package_sha256"] == package
    write(out, "combined", dict(result, phase="complete", native_router_calls_per_marker=48))


def write(folder, name, value):
    temporary = folder / (name + ".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(folder / (name + ".json"))


if __name__ == "__main__":
    output = ROOT / "results" / HERE.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], output)
    except Exception:
        write(output, "c4-error", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
