"""Profile solo BF16 projections with immutable weights, independent CPU FP32 results and exclusive GPU timing."""

import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from urllib.request import Request, urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = (
    "stock",
    "same_geometry",
    "transpose",
    "paired_load",
    "transpose_paired",
    "two_warps_per_row",
    "four_warps_per_row",
)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_array(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def local_inputs(fixture, tmp, local):
    def bound(source):
        if local:
            name = source["filename"]
            p = local / name
        else:
            folder = HERE.parent / source["directory"]
            assert digest(folder / "files.json") == source["package_sha256"]
            p = folder / source["filename"]
        assert digest(p) == source["sha256"]
        return p

    encoder = bound(fixture["encoder"])
    spec = importlib.util.spec_from_file_location("packed_fixture", encoder)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    vectors = np.load(bound(fixture["inputs"]), allow_pickle=False).astype(
        "<f4", copy=False
    )
    assert vectors.shape == (8, 4608) and np.isfinite(vectors).all()
    arrays = {}
    for name, value in fixture["weights"].items():
        ref = value["receipt"]
        if "source" in value:
            p = bound(value["source"])
        elif local:
            p = local / "gate.bf16"
        else:
            p = tmp / "gate.bf16"
            lo, hi = ref["start"], ref["end"]
            with urlopen(
                Request(
                    ref["source_url"] + f"?memra_solo_gate={lo}",
                    headers={
                        "Range": f"bytes={lo}-{hi - 1}",
                        "Accept-Encoding": "identity",
                    },
                ),
                timeout=120,
            ) as response:
                assert (
                    response.status == 206
                    and response.headers["Content-Range"]
                    == f"bytes {lo}-{hi - 1}/{ref['shard_bytes']}"
                )
                p.write_bytes(response.read())
        assert digest(p) == ref["source_sha256"]
        arrays[name] = mod.encode(p, ref)
    return vectors, arrays


def suite_inputs(names, k, vectors):
    if k == 6144:
        # No captured attention-output vector of this width is in the deployment package.
        return np.ascontiguousarray(
            np.concatenate((vectors, np.roll(vectors, -1, axis=0)[:, :1536]), axis=1)[
                :, None, :
            ]
        )
    # Q, relative, sink and attention gate share a vector in the native grouped launch.
    offsets = {"key": 1, "value": 2}
    return np.ascontiguousarray(
        np.stack([np.roll(vectors, -offsets.get(n, 0), axis=0) for n in names], axis=1)
    )


def cpu_reference(local, output):
    fixture = read(HERE / "fixtures.json")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cc = [
            "c++",
            "-O3",
            "-march=native",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            str(HERE / "reference.cpp"),
            "-o",
            str(tmp / "ref.so"),
        ]
        subprocess.run(cc, check=True)
        fn = ctypes.CDLL(str(tmp / "ref.so")).reference
        fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 3
        fn.restype = None
        vectors, arrays = local_inputs(fixture, tmp, local)
        suites = {}
        for suite, names in fixture["suites"].items():
            rows = [fixture["weights"][n]["receipt"]["shape"][0] for n in names]
            k = fixture["weights"][names[0]]["receipt"]["shape"][1]
            x = suite_inputs(names, k, vectors)
            y = np.full((8, sum(rows)), np.nan, "<f4")
            off = 0
            for i, (name, n) in enumerate(zip(names, rows, strict=True)):
                for h in range(8):
                    fn(
                        n,
                        k,
                        arrays[name][0].ctypes.data,
                        x[h, i].ctypes.data,
                        y[h, off:].ctypes.data,
                    )
                off += n
            assert np.isfinite(y).all()
            suites[suite] = dict(
                output_sha256=sha_array(y),
                rows=rows,
                inputs_sha256=sha_array(x),
                outputs=int(y.size),
            )
    check = dict(
        fixtures_sha256=digest(HERE / "fixtures.json"),
        reference_sha256=digest(HERE / "reference.cpp"),
        suites=suites,
        scope="Independent CPU std::fma on raw checkpoint BF16, ordered 16-input groups, eight inputs per matrix. The 6144-wide output probe concatenates two captured rows. Operator replay inputs are distinct from end-to-end model trajectories.",
    )
    output.write_text(json.dumps(check, indent=2) + "\n")


def main(package):
    manifest = HERE / "files.json"
    assert digest(manifest) == package
    assert all(digest(HERE / n) == v for n, v in read(manifest).items())
    fixture = read(HERE / "fixtures.json")
    cpu = read(HERE / "cpu-proof.json")
    build = read(HERE / "build.json")
    assert cpu["fixtures_sha256"] == digest(HERE / "fixtures.json")
    binary = Path(build["directory"]) / "operator.so"
    assert digest(binary) == build["binary_sha256"]
    fn = ctypes.CDLL(str(binary)).measure_solo
    fn.argtypes = (
        [ctypes.c_int, ctypes.c_int]
        + [ctypes.c_void_p] * 5
        + [ctypes.c_int] * 3
        + [ctypes.c_void_p] * 2
    )
    fn.restype = ctypes.c_int
    out = HERE.parent.parent / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        pending = out / (name + ".pending")
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        pending.replace(out / (name + ".json"))

    def gpu():
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,pstate,clocks.current.memory,clocks.current.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    result = dict(
        package_sha256=package,
        checkpoint=fixture["checkpoint"],
        build_sha256=digest(HERE / "build.json"),
        cpu_proof_sha256=digest(HERE / "cpu-proof.json"),
        gpu_before=gpu(),
        arms=ARMS,
        suites={},
        phase="encoding",
    )
    assert result["gpu_before"].startswith(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition,"
    )
    save("solo-gemv", result)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        vectors, arrays = local_inputs(fixture, Path(tmp), None)
        for suite, names in fixture["suites"].items():
            gold = cpu["suites"][suite]
            rows = np.array(gold["rows"], dtype=np.int32)
            k = fixture["weights"][names[0]]["receipt"]["shape"][1]
            x = suite_inputs(names, k, vectors)
            assert sha_array(x) == gold["inputs_sha256"]
            storage = [arrays[n][1] for n in names]
            tables = [arrays[n][2] for n in names]
            sz = np.array([s.nbytes for s in storage], dtype=np.uintp)
            data = np.array([s.ctypes.data for s in storage], dtype=np.uintp)
            desc = np.array([t.ctypes.data for t in tables], dtype=np.uintp)
            result["suites"][suite] = {}
            for cold in (True, False):
                rounds = 28
                y = np.full((8, sum(rows)), np.nan, "<f4")
                ms = np.full((rounds, len(ARMS)), np.nan, "<f4")
                result.update(phase="profiling", active=suite, cold=cold)
                save("solo-gemv", result)
                rc = fn(
                    len(names),
                    k,
                    rows.ctypes.data,
                    sz.ctypes.data,
                    data.ctypes.data,
                    desc.ctypes.data,
                    x.ctypes.data,
                    8,
                    rounds,
                    int(cold),
                    ms.ctypes.data,
                    y.ctypes.data,
                )
                assert rc == 0, (suite, cold, rc)
                assert (
                    np.isfinite(ms).all()
                    and (ms > 0).all()
                    and sha_array(y) == gold["output_sha256"]
                )
                result["suites"][suite]["cold" if cold else "warm"] = dict(
                    raw_ms=ms.tolist(),
                    median_ms=np.median(ms, axis=0).tolist(),
                    median_paired_speedup=np.median(ms[:, :1] / ms, axis=0).tolist(),
                    faster_than_stock_rounds=(ms < ms[:, :1]).sum(axis=0).tolist(),
                    output_sha256=sha_array(y),
                    checked_outputs=int(y.size),
                    exact=True,
                )
                save("solo-gemv", result)
    result.update(phase="complete", gpu_after=gpu())
    save("solo-gemv", result)


if __name__ == "__main__":
    if sys.argv[1] == "--cpu":
        cpu_reference(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        try:
            main(sys.argv[1])
        except Exception:
            out = HERE.parent.parent / "results" / HERE.name
            out.mkdir(parents=True, exist_ok=True)
            p = out / "solo-gemv-error.pending"
            p.write_text(
                json.dumps(
                    dict(package_sha256=sys.argv[1], error=traceback.format_exc())
                )
                + "\n"
            )
            p.replace(out / "solo-gemv-error.json")
            raise
