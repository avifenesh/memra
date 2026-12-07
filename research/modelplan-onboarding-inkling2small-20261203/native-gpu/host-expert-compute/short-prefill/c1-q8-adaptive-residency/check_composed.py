"""Exercise the actual sponsor-side runtime and both authenticated load inputs without a GPU lease."""

from hashlib import file_digest
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


def check(folder, package, engine):
    spec = importlib.util.spec_from_file_location(
        "solo_placement_package", folder / "run.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    def sha(p):
        with p.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    with driver.runtime(folder, package, engine) as (built, identity):
        focus = driver.module("solo_placement_service", built / "focused_serving.py")
        read = focus.read
        setting = read(built / "control-setting.json")
        assert setting["control_report_sha256"] == sha(built / "serving-control.json")
        assert (
            sha(built / "visit-retention.native")
            == read(built / "cache-build.json")["binary_sha256"]
        )
        with tempfile.TemporaryDirectory(dir=built.parent) as tmp:

            class CheckedLoader(Exception):
                pass

            def at_loader(*args):
                raise CheckedLoader

            actual_layout = focus.solo.layout
            source = read(built / "serving-control.json")
            common = {k: source[k] for k in ("gpu", "checkpoint")}
            common["package_sha256"] = package
            members = [{"case": c} for c in read(built / "armed.json")["cases"]]
            try:
                focus.solo.layout = at_loader
                focus.run(
                    built,
                    Path(tmp),
                    common,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    members,
                )
            except CheckedLoader:
                start = read(Path(tmp) / "placement-run.json")
                assert (
                    start["phase"] == "loading"
                    and start["active_order"] == 0
                    and len(start["expected_heads"]) == 28
                )
            finally:
                focus.solo.layout = actual_layout
            assert (Path(tmp) / "placement-run.json").is_file()
            test_file = Path(tmp) / "small-backing"
            test_file.write_bytes(b"x" * 8192)
            backing_sample = focus.backing_sample(os.getpid(), test_file)
            assert (
                backing_sample["overlay_file_bytes"] == 8192
                and backing_sample["overlay_pages"] >= 1
            )
            assert backing_sample["counters"]["minor_faults"] >= 0
            signatures = [
                focus.identity(
                    built, focus.inputs(built, Path(tmp), expanded), expanded
                )
                for expanded in (False, True)
            ]
            original, candidate = signatures
            donor_count = len(setting["donated_file_experts"])
            original_files = len(setting["original_file_experts"])
            assert original["fixed_experts"] - candidate[
                "fixed_experts"
            ] == donor_count and all(
                b - a == donor_count
                for a, b in zip(original["tiers"], candidate["tiers"], strict=True)
            )
            assert (
                donor_count > 0
                and original["tiers"][-1] == 426
                and len(setting["borrowed_tier_bytes"]) == len(candidate["tiers"]) == 9
            )
            assert original["sparse_wave_bytes"] == candidate["sparse_wave_bytes"] and (
                original["file_experts"],
                candidate["file_experts"],
            ) == (original_files, original_files + donor_count)
        shapes = (
            {"tokens": [2], "append": True, "max_tokens": 1, "session": 1},
            {"tokens": [2], "append": False, "max_tokens": 1, "session": 1},
            {"memory_state": True},
            {"prefill_sessions": [[1, 0, [2, 3], True]]},
        )
        checked = 0
        for decay in (False, True):
            for segmented in (False, True):
                sink = StringIO()
                wire = SimpleNamespace(
                    stdin=sink, proc=SimpleNamespace(pid=1, stdout=None)
                )
                client = focus.DecayedAdmission(wire, decay, segmented=segmented)
                capture = focus.RouteAdmission(wire, decay, segmented=segmented)
                for i, request in enumerate(shapes):
                    client.stdin.write(json.dumps(request))
                    actual = json.loads(sink.getvalue().splitlines()[-1])
                    assert all(actual[k] == v for k, v in request.items())
                    assert (
                        actual["router_shortlist"]
                        and actual["solo_bf16_projections"] == (i == 0)
                        and actual.get("solo_visit_decay", False) == (i == 0 and decay)
                    )
                    if i == 0:
                        assert actual["segmented_uploads"] == segmented
                    capture.stdin.write(json.dumps(request))
                    diagnostic = json.loads(sink.getvalue().splitlines()[-1])
                    assert diagnostic.get("capture_expert_routes", False) == (i == 0)
                    diagnostic.pop("capture_expert_routes", None)
                    assert diagnostic == actual
                    checked += 1
        return dict(
            package_sha256=package,
            composed_manifest_sha256=identity,
            native_sha256=sha(built / "visit-retention.native"),
            request_checks=checked,
            route_request_checks=checked,
            layouts=signatures,
            control=setting,
            host_memory_kib=focus.memory_kib(1)["host"],
            backing_sampling_check=backing_sample,
            checked_measured_run_initialization=True,
        )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))))
