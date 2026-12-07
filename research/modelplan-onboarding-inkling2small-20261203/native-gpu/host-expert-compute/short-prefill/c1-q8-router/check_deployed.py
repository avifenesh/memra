"""Exercise the deployed composer's imports through its real serving driver on the sponsor."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


class Imported(Exception):
    pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(directory, expected):
    assert sha(directory / "files.json") == expected
    spec = importlib.util.spec_from_file_location("solo_package", directory / "run.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    receipt = {}

    def on_import(frame, event, _):
        if event != "return" or frame.f_code.co_name != "<module>":
            return
        source = Path(frame.f_code.co_filename)
        if source.name != "focused_serving.py" or source.parent.name != "runtime":
            return
        if frame.f_globals.get("__name__") == "cache_control":
            return
        assert callable(frame.f_globals["run"])
        cache = sys.modules["cache_control"]
        if "retention_trial" in frame.f_globals:
            # The retained-slot driver imports the scorer inside its cold-Q8 branch.
            from cache_control import natural_grades
            assert frame.f_globals["retention_trial"].load_mixed is cache.load_mixed
            assert callable(natural_grades) and natural_grades is cache.natural_grades
        else:
            assert frame.f_globals["natural_grades"] is cache.natural_grades
        runtime = source.parent
        assert sha(runtime / "cache_control.py") == "4ba47a2784c56f35dda30f2aa41fbfadfba57526dfd544f9aa5f36d1af9af102"
        assert sha(source) == sha(directory / "focused_serving.py")
        build = json.loads((runtime / "cache-build.json").read_bytes())
        assert sha(runtime / "visit-retention.native") == build["binary_sha256"]
        assert sha(runtime / "trajectories.json") == "34ec81bfb2e3bb55a4ecdd0febaae6062654783e4edd64cca63c18f9122ca18b"
        receipt.update(package_sha256=expected, composed_manifest_sha256=sha(runtime / "files.json"),
                       native_sha256=build["binary_sha256"], focused_driver_sha256=sha(source),
                       cache_control_sha256=sha(runtime / "cache_control.py"),
                       scope="Authenticated deployed runtime, imported the real scoring and serving modules before loading the model.")
        raise Imported

    try:
        with tempfile.TemporaryDirectory() as output:
            sys.setprofile(on_import)
            wrapper.main(expected, Path(output))
    except Imported:
        pass
    finally:
        sys.setprofile(None)
    assert receipt
    return receipt


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2]), indent=2))
