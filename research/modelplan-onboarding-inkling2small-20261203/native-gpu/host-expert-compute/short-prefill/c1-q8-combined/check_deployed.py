"""Authenticate the staged shortlist launcher and the imported serving protocol on the sponsor."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CompositionChecked(Exception):
    pass


def check(folder, package):
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("combined_package", folder / "run.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    receipt = {}

    def on_return(frame, event, _):
        if event != "return" or frame.f_code.co_name != "<module>":
            return
        module = Path(frame.f_code.co_filename)
        if module.name != "focused_serving.py" or module.parent.name != "runtime":
            return
        if frame.f_globals.get("__name__") == "cache_control":
            return
        runtime = module.parent
        assert sha(runtime / "host-budget-launcher") == sha(folder / "host-budget-launcher")
        assert sha(module) == sha(folder / "focused_serving.py")
        assert frame.f_globals["natural_grades"] is sys.modules["cache_control"].natural_grades
        build = json.loads((runtime / "cache-build.json").read_bytes())
        assert sha(runtime / "visit-retention.native") == build["binary_sha256"]
        receipt.update(package_sha256=package, native_sha256=build["binary_sha256"],
                       launcher_sha256=sha(runtime / "host-budget-launcher"), driver_sha256=sha(module),
                       runtime_manifest_sha256=sha(runtime / "files.json"))
        raise CompositionChecked

    with tempfile.TemporaryDirectory() as out:
        try:
            sys.setprofile(on_return)
            wrapper.main(package, Path(out))
        except CompositionChecked:
            pass
        finally:
            sys.setprofile(None)
    assert receipt
    return receipt


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2]), indent=2))
