"""Measure residency and retention together on exactly the same held-out decode grants."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from study import apply, read, reductions, save, sha

RETENTION_COMMIT = "981bdb4d981a5d104436a23e9e54768017b47522"


def compare(repo, methods, fixture, reference, policy, heldout, output):
    prior = read(reference)
    evaluation = read(heldout)
    fitted = read(policy)
    assert evaluation["policy_file_sha256"] == sha(policy)
    assert prior["fixture_sha256"] == evaluation["fixture_sha256"] == sha(fixture)
    with np.load(fixture, allow_pickle=False) as f:
        names = f["names"].tolist()
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        original, slots = f["host_bytes"], f["slots"]
    candidate = apply(original, fitted["moves"])
    totals = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("decode_slots.rs", "decode_visits.rs"):
            data = subprocess.check_output(
                [
                    "git",
                    "-C",
                    repo,
                    "show",
                    f"{RETENTION_COMMIT}:crates/memra-engine/src/inkling2_gpu/{name}",
                ]
            )
            path = work / name
            path.write_bytes(data)
            assert sha(path) == prior["production_source_sha256"][name]
        shutil.copyfile(methods / "retention.rs", work / "main.rs")
        assert sha(work / "main.rs") == prior["comparator_sha256"]
        subprocess.run(
            ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "compare"],
            check=True,
        )
        routes.tofile(work / "routes")
        slots.astype("<u4").tofile(work / "slots")
        for place, sizes in (("stock", original), ("swaps", candidate)):
            sizes.astype("<u4").tofile(work / "sizes")
            subprocess.run(
                [
                    work / "compare",
                    *(work / n for n in ("routes", "sizes", "slots", "counts")),
                ],
                check=True,
            )
            counts = np.fromfile(work / "counts", dtype="<u8").reshape(
                len(names), 63, 48, 4
            )
            for mode, col in (("native", 0), ("decayed", 2)):
                amounts = counts[:, :, :, col].sum(axis=2)
                fills = counts[:, :, :, col + 1].sum(axis=2)
                totals[place, mode] = dict(
                    full=amounts.sum(axis=1),
                    late=amounts[:, 33:].sum(axis=1),
                    late_fills=fills[:, 33:].sum(axis=1),
                )
                if place == "stock":
                    for i, case in enumerate(names):
                        checks = prior["cases"][case]
                        for label, suffix in (
                            ("full", "full"),
                            ("late", "late"),
                            ("late_fills", "late_slot_fills"),
                        ):
                            assert (
                                int(totals[place, mode][label][i])
                                == checks[f"{mode}_{suffix}"]
                            )
    for i, case in enumerate(names):
        assert (
            int(totals["swaps", "native"]["full"][i])
            == evaluation["windows"][case]["candidate_decode_bytes"]
        )
        assert (
            int(totals["swaps", "native"]["late"][i])
            == evaluation["windows"][case]["candidate_late_bytes"]
        )
    pairs = {}
    for name, control, treatment in (
        ("decay_only", ("stock", "native"), ("stock", "decayed")),
        ("swaps_only", ("stock", "native"), ("swaps", "native")),
        ("combined", ("stock", "native"), ("swaps", "decayed")),
        ("swaps_given_decay", ("stock", "decayed"), ("swaps", "decayed")),
    ):
        pairs[name] = {
            key: reductions(totals[control][key], totals[treatment][key])
            for key in ("full", "late", "late_fills")
        }
    sample = {
        f"{p}_{m}": {k: [int(n) for n in v] for k, v in cols.items()}
        for (p, m), cols in totals.items()
    }
    save(
        output,
        dict(
            checkpoint=fitted["checkpoint"],
            native_revision=RETENTION_COMMIT,
            policy_file_sha256=sha(policy),
            fixture_sha256=sha(fixture),
            prior_retention_sha256=sha(reference),
            windows=names,
            paired_reductions=pairs,
            bytes=sample,
            scope="Native CPU replay on identical frozen Q8 routes. Transfer savings overlap. Rates, grades and sparse-loader behavior require separate tests.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "repo",
        "methods",
        "fixture",
        "reference",
        "policy",
        "heldout",
        "output",
    ):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
