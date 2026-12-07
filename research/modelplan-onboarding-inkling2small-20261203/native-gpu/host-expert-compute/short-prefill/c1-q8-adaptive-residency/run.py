"""Compose the qualified solo engine with the sponsor's authenticated expanded expert layout."""

from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
SOLO = "227e9a182778cf9ec3d334c69d8e524763f177333607204d3b500b6668cde22e"
DECAY = "10f7c6d0a01776f0f25f71871206373c6e622e9e590cabae47baf4de060fed35"
PLACEMENT = "bc7c19f1f84d7c26c5ed15392af09ecf2c64332f5477919d79022dfd70c9156a"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@contextmanager
def runtime(folder, package, engine):
    solo = engine / ("memra-mel-c1-q8-solo-projections-" + SOLO[:16])
    decay = engine / ("memra-mel-c1-q8-visit-decay-" + DECAY[:16])
    placement = engine / ("memra-mel-c4-q8-adaptive-residency-" + PLACEMENT[:16])
    # Verify the trusted parent driver before importing it or its dependency.
    from hashlib import file_digest

    def sha(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    assert sha(solo / "files.json") == SOLO
    assert (
        sha(solo / "run.py") == json.loads((solo / "files.json").read_bytes())["run.py"]
    )
    projection = module("qualified_solo_driver", solo / "run.py")
    base = engine / ("memra-mel-kv-c4-k8v5-" + projection.BASE[:16])
    assert (
        sha(base / "run.py")
        == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    )
    driver = module("kv_driver", base / "run.py")
    prior = engine / ("memra-mel-c1-q8-segmented-" + projection.SOLO[:16])
    control = engine / ("memra-mel-serving-77-" + driver.CONTROL[:16])
    for path, digest in (
        (base, projection.BASE),
        (solo, SOLO),
        (decay, DECAY),
        (placement, PLACEMENT),
        (control, driver.CONTROL),
    ):
        driver.verify(path, digest)
    own = driver.verify(folder, package)
    sources = projection.overrides(
        base, prior, driver.verify(prior, projection.SOLO), solo, True
    )
    sources["projection_control.py"] = solo / "focused_serving.py"
    sources["solo_decay_admission.py"] = decay / "focused_serving.py"
    for name in ("cache-build.json", "visit-retention.native"):
        sources[name] = decay / name
    sources["candidate-policy.json"] = placement / "candidate-policy.json"
    sources.update({name: folder / name for name in own if name != "run.py"})
    composition = json.loads((control / "comparison.json").read_bytes())
    composition["overrides"].update({name: name for name in sources})
    with tempfile.TemporaryDirectory(prefix="solo-residency-", dir=engine) as temp:
        overlay, composed = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        composed.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        identity = module("source_composer", control / "run.py").compose(
            engine / composition["parent_directory"], overlay, composed, composition
        )
        sys.path[:0] = [
            str(composed),
            str(engine / "layby-python-aiohttp-3.12.15"),
            str(engine / "mel-runtime-py313/deps"),
        ]
        yield composed, identity


if __name__ == "__main__":
    out = ENGINE.parent / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        with runtime(HERE, sys.argv[1], ENGINE) as (composed, identity):
            module("visit_trial", composed / "run.py").main(
                identity, out, backed_package=sys.argv[1]
            )
    except Exception:
        temp = out / "c4-error.pending"
        temp.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        temp.replace(out / "c4-error.json")
        raise
