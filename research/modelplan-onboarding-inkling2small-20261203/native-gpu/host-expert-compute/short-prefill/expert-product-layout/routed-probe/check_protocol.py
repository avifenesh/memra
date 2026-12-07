"""Replay recorded operator events against the timing parser and check damaged records."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kv-c4-k8v5/extent-backing"))
from run import ARMS, ORDERS, parse


def run():
    raw = (HERE.parent / "product-report.json").read_bytes()
    source = json.loads(raw)
    assert source["phase"] == "complete"
    cells = 0
    statistics = 0
    for precision, rows in source["cases"].items():
        assert precision in ("3", "4")
        lines = []
        original = {}
        for part, role in enumerate(("gate", "up", "down")):
            for cold, label in enumerate(("warm", "cold")):
                name = f"{role}_{label}"
                case = rows[f"{role}_8pairs_{label}"]
                original[name] = case["halves"]
                reps = 1 if cold else 24
                for cycle in range(16):
                    for arm in ORDERS[cycle % 4]:
                        us = case["raw_us"][str(cycle)][ARMS[arm]]
                        lines.append(
                            f"{part}\t8\t{cold}\t{cycle}\t{arm}\t{reps}\t{us * reps / 1000:.16g}"
                        )
        result = parse("\n".join(lines), 8)
        cells += len(lines)
        for name, case in result.items():
            for half, arms in case["halves"].items():
                for arm, timing in arms.items():
                    target = original[name][half][arm]
                    assert isclose(
                        timing["median_us"], target["median_us"], rel_tol=1e-13
                    )
                    assert isclose(
                        timing["paired_speedup"],
                        target["paired_speedup_vs_native"],
                        rel_tol=1e-13,
                    )
                    statistics += 2
    failures = []
    for name, field, replacement in (
        ("width", 1, "32"),
        ("arm_order", 4, "1"),
        ("warm_repetitions", 5, "1"),
    ):
        fields = lines[0].split("\t")
        fields[field] = replacement
        damaged = ["\t".join(fields), *lines[1:]]
        try:
            parse("\n".join(damaged), 8)
        except AssertionError:
            failures.append(name)
        else:
            raise AssertionError(name)
    proof = dict(
        source_sha256=sha256(raw).hexdigest(),
        parser_sha256=sha256((HERE / "run.py").read_bytes()).hexdigest(),
        precision_cases=2,
        historical_events=cells,
        matched_statistics=statistics,
        rejected=failures,
    )
    (HERE / "protocol-check.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof)


if __name__ == "__main__":
    run()
