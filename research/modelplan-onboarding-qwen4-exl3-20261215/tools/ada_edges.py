"""Generate co-prefill tail probes without exposing the original retrieval case."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--tether", action="store_true", help="Short budgets and Tether sink/window boundaries")
    args = parser.parse_args()
    cases = json.loads((args.inputs / "cases.json").read_text())
    source, = [c["ids"] for c in cases if c["name"] == "retrieve-3000"]
    n = args.chunk
    if args.tether and (n != 128 or len(source) < 1067):
        parser.error("Tether fixture needs chunk 128 and 1067 input tokens")
    if not 10 <= n <= len(source) // 5:
        parser.error("chunk must fit four complete windows and a tail")
    lengths = sorted({2, 10, n - 1, n, *(n + i for i in range(1, 10)),
                      2*n - 1, 2*n, 2*n + 1, 4*n + 1, len(source)})
    rows = [dict(name=f"edge-{size}", kind="boundary", ids=source[:size], limit=64, answer=None)
            for size in lengths]
    if args.tether:
        rows = []
        lengths = [1, 1, 1, 15, 16, 17, 127, 128, 129, 1023, 1024, 1025, 1067]
        for size, limit in zip(lengths, [*range(1, 13), 23], strict=True):
            ids = source[:size]
            if size in (16, 129, 1024):
                ids[-1] = 248044
            rows.append(dict(name=f"prefix-{size}-{limit}", kind="boundary", ids=ids, limit=limit, answer=None))
    args.out.mkdir()
    (args.out / "cases.json").write_text(json.dumps(rows))
    with (args.out / "test.jsonl").open("x") as out:
        for row in rows:
            payload = row if args.tether else {k: v for k, v in row.items() if k != "answer"}
            print(json.dumps(payload), file=out)


if __name__ == "__main__":
    main()
