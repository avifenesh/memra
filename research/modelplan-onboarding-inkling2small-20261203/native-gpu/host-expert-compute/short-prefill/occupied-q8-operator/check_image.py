"""Authenticate all four Q8 attention kernel encodings against the qualified executable."""

from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys


def main(compiler, executable, operator):
    tools = runpy.run_path(str(compiler))
    roles = {**tools["SERIAL"], **tools["JOINT"]}
    images = {
        name: tools["kernels"](path, roles)
        for name, path in [("qualified_native", executable), ("operator", operator)]
    }
    hashes = {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in [
            ("qualified_native", executable),
            ("operator", operator),
            ("compiler", compiler),
        ]
    }
    for role in roles:
        assert images["qualified_native"][role] == images["operator"][role], role
    return dict(hashes=hashes, roles=images["qualified_native"])


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
