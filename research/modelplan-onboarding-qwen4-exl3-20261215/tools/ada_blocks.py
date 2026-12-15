"""Build aligned draft-head shortlists from a separate frequency ranking."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[16384, 32768, 65536])
    parser.add_argument("--vocab", type=int, default=248077)
    args = parser.parse_args()
    ids = [int(line.split()[0]) for line in args.ranks.read_text().splitlines()
           if line.strip() and not line.lstrip().startswith("#")]
    if len(set(ids)) != len(ids) or any(i < 0 or i >= args.vocab for i in ids):
        raise ValueError("invalid ranking")
    # Approximate Zipf mass; never include a partially padded final block.
    masses = Counter()
    for rank, token in enumerate(ids, 1):
        if token // 128 < args.vocab // 128:
            masses[token // 128] += 1 / rank
    args.directory.mkdir(parents=True, exist_ok=True)
    print("source", hashlib.sha256(args.ranks.read_bytes()).hexdigest())
    for width in args.widths:
        if width <= 0 or width % 128 or width > 128 * len(masses):
            raise ValueError("invalid block budget")
        blocks = [block for block, _ in masses.most_common(width // 128)]
        out = args.directory / f"draft-{width}.ids"
        out.write_text("".join(f"{block * 128 + i}\n" for block in blocks for i in range(128)))
        print(width, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
