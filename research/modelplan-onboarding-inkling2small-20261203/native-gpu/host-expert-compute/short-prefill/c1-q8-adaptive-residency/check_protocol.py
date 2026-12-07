"""Exercise the bracket verifier on archived native and Layby records. Placement metadata is simulated."""

from copy import deepcopy
import base64
import gzip
from pathlib import Path
import shutil
import tarfile
import tempfile
from placement_receipt import archive, read, sha, verify
from reconcile import backing_weights, save

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def check():
    prior = SHORT / "c1-q8-solo-projections"
    raw = prior / "verified-client-records.tar.gz"
    source = read(prior / "original-client-check.json")
    assert sha(raw) == source["archive_sha256"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        hist = work / "history"
        hist.mkdir()
        with tarfile.open(raw) as bundle:
            bundle.extractall(hist, filter="data")
        report = read(hist / "c1-trace.json")
        assert source["report_sha256"] == sha(hist / "c1-trace.json")
        stage = read(HERE / "preflight-initial.json")
        fixed = stage["layouts"]
        grade = report["quality"]["grades"]["tuned"]
        q = report["quality"]
        heads = {k: v["sha256"] for k, v in q["heads"].items()}
        uncertain = sorted(
            k for k, p in q["control_top_probability"].items() if p <= 0.9
        )
        budget = read(HERE / "disk/disk-stages.json")["page_bytes"]
        expected = read(SHORT / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]["ready"]
        base_overlay = read(SHORT / "kv-c4-k8v5/extent-backing/full-verification.json")
        cases = [c["case"] for c in report["rounds"][1]["cases"]]
        validation = dict(
            phase="complete",
            loads=[],
            cases=cases,
            expected_heads=heads,
            expected_grades=grade,
            checkpoint=report["checkpoint"],
            package_sha256="receipt-schema-fixture",
            setting=dict(stage["control"], **backing_weights()),
        )
        for i, (arm, rounds) in enumerate(
            (
                ("control", [(0, 1)]),
                ("expanded", [(1, 1), (2, 2)]),
                ("control", [(3, 2)]),
            )
        ):
            expanded = arm == "expanded"
            folder = work / f"model-{i}"
            folder.mkdir()
            placement = dict(
                fixed[int(expanded)],
                sparse_wave_bytes=dict(budget),
                file_experts=(782 if expanded else 443),
            )
            ready = dict(
                expected,
                fixed_experts=placement["fixed_experts"],
                decode_cache_bytes=placement["base_cache_bytes"],
            )
            overlay = dict(
                base_overlay,
                count=placement["file_experts"],
                planes=12 * placement["file_experts"],
            )
            save(folder / "ready.json", {"ready": ready})
            save(folder / "overlay-build.json", overlay)
            activity = [
                dict(x, arm=arm)
                for x in report["activity"]["steps"]
                if x["arm"] == "tuned"
            ]
            tiers = {
                k: [
                    dict(
                        tier=8,
                        borrowed_bytes=stage["control"]["borrowed_tier_bytes"][-1],
                        slots=placement["tiers"][-1],
                    )
                ]
                * 2
                for k in {x["case"] for x in activity}
            }
            load = dict(
                arm=arm,
                directory=folder.name,
                rounds=[],
                placement=placement,
                ready=ready,
                overlay=overlay,
                heads=dict(heads),
                grades=grade,
                uncertain_heads=uncertain,
                activity={"steps": activity},
                late_tiers=tiers,
                captured_routes={},
            )
            for idx, n in rounds:
                rnd = report["rounds"][n]
                load["rounds"].append(
                    dict(
                        index=idx,
                        cases=rnd["cases"],
                        tok_s=rnd["late_tok_s"],
                        median_ttft_s=rnd["median_ttft_s"],
                    )
                )
                for row in rnd["cases"]:
                    name = row["case"]
                    wire = SHORT / "c1-q8-expert-residency/frozen-wire"
                    ref = read(wire / "inputs.json")["cases"][name]
                    payload = wire / ref["path"]
                    assert sha(payload) == ref["sha256"]
                    load["captured_routes"][name] = dict(
                        sha256=ref["sha256"],
                        ids_gzip_b64=base64.b64encode(
                            gzip.compress(payload.read_bytes(), mtime=0)
                        ).decode("ascii"),
                        generated_ids=row["generated_ids"],
                        native_steps=[
                            {k: s[k] for k in ("slot", "position", "counts")}
                            for s in row["steps"]
                        ],
                    )
                    src = hist / report["directory"] / f"{n}-tuned-{name}"
                    shutil.copytree(src, folder / f"{idx}-{name}")
            validation["loads"].append(load)
        path = work / "placement-run.json"
        save(path, validation)
        receipt = verify(work)
        assert (
            receipt["quality_preserved"]
            and not receipt["promoted"]
            and receipt["exact_heads_per_load"] == [28, 28, 28]
        )
        archive(work)
        reopened = work / "reopened"
        reopened.mkdir()
        with tarfile.open(work / "original-records.tar.gz") as bundle:
            assert len(bundle.getmembers()) == 55
            bundle.extractall(reopened, filter="data")
        assert verify(reopened) == receipt
        broken = deepcopy(validation)
        broken["loads"][1]["heads"][uncertain[0]] = "0" * 64
        save(path, broken)
        bad = verify(work)
        assert (
            not bad["quality_preserved"]
            and not bad["promoted"]
            and bad["exact_heads_per_load"] == [28, 27, 28]
        )
        broken = deepcopy(validation)
        broken["loads"][1]["placement"]["sparse_wave_bytes"]["host"] += 4096
        save(path, broken)
        try:
            verify(work)
        except AssertionError:
            pass
        else:
            raise AssertionError("changed host charge accepted")
        save(path, validation)
        f = work / "model-0" / ("0-" + cases[0]) / "turns.jsonl"
        f.write_text(f.read_text().replace('"client_output_ids":', '"wrong_ids":'))
        try:
            verify(work)
        except (AssertionError, KeyError):
            pass
        else:
            raise AssertionError("modified original turn accepted")
        return dict(
            archive_sha256=sha(raw),
            source_report_sha256=source["report_sha256"],
            unique_original_turns=8,
            verified_bracket_turn_records=16,
            late_grants=480,
            checked_cuda_pairs=sum(len(p["marked_steps"]) for p in receipt["paired"]),
            archived_unique_donor_bytes_by_case={
                k: v["files"]["donated_file_experts"]["unique_source_bytes"]
                for k, v in receipt["untimed_file_route_profiles"][0].items()
            },
            rejected_changed_head=True,
            rejected_different_host_charge=True,
            rejected_invalid_turn=True,
            reconstructed_archive_members=55,
            scope="Control-schema test using two original tuned rounds across three simulated loads. File-backed placement and native service still need actual hardware execution.",
        )


if __name__ == "__main__":
    save(HERE / "protocol-check.json", check())
