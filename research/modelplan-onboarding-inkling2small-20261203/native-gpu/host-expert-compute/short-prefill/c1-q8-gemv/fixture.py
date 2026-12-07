"""Bind the operator inputs to deployed packages of the selected checkpoint."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def existing(lane, filename):
    folder = SHORT / lane
    j = read(folder / "job.json")
    files = folder / "files.json"
    assert digest(files) == j["package_sha256"]
    assert read(files)[filename] == digest(folder / filename)
    return dict(
        directory=Path(j["output"]).name,
        package_sha256=j["package_sha256"],
        filename=filename,
        sha256=digest(folder / filename),
    )


def main():
    weights = {}
    inputs = read(SHORT / "narrow-columns/inputs.json")
    for name, record, lane, filename in [
        ("query", read(SHORT / "small-row/query-weight.json"), "small-row", "wq.bf16"),
        ("output", read(SHORT / "wide-decode/weight.json"), "wide-decode", "wo.bf16"),
    ]:
        weights[name] = dict(receipt=record, source=existing(lane, filename))
    for rec in read(SHORT / "projection-shapes/projections.json"):
        name = rec["file"].split(".")[0]
        weights[name] = dict(
            receipt=rec["tensor"], source=existing("projection-shapes", rec["file"])
        )
    value = read(SHORT / "narrow-columns/group-shared-fixture.json")["weights"]["value"]
    weights["value"] = dict(
        receipt=value, source=existing("narrow-columns", "value.bf16")
    )
    gate = read(HERE / "gate-source.json")
    weights["gate"] = dict(receipt=gate)
    assert all(
        d["receipt"]["revision"] == gate["revision"]
        and (
            d["source"]["sha256"] == d["receipt"]["source_sha256"]
            if "source" in d
            else True
        )
        for d in weights.values()
    )
    result = dict(
        checkpoint=gate["revision"],
        weights=weights,
        inputs=existing("narrow-columns", "inputs.npy"),
        input_evidence=inputs,
        encoder=existing("projection-shapes", "run.py"),
        suites={
            "attention_inputs": ["query", "relative", "sink", "gate", "key", "value"],
            "expert_router": ["router"],
            "attention_output": ["output"],
        },
    )
    (HERE / "fixtures.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
