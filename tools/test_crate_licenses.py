#!/usr/bin/env python3
"""Every published crate ships the license texts: Cargo packages only the crate's own directory,
so each one carries copies of the root LICENSE-APACHE and LICENSE-MIT, byte for byte."""
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ("LICENSE-APACHE", "LICENSE-MIT")


def published_crates():
    for manifest in sorted(ROOT.glob("crates/*/Cargo.toml")):
        if tomllib.loads(manifest.read_text()).get("package", {}).get("publish", True) is not False:
            yield manifest.parent


class CrateLicenses(unittest.TestCase):
    def test_every_published_crate_carries_the_root_texts(self):
        crates = list(published_crates())
        self.assertTrue(crates)
        for crate in crates:
            for name in TEXTS:
                with self.subTest(crate=crate.name, text=name):
                    copy = crate / name
                    self.assertTrue(copy.is_file() and not copy.is_symlink(), f"{copy} is missing or a symlink")
                    self.assertEqual(copy.read_bytes(), (ROOT / name).read_bytes(), f"{copy} differs from {name}")


if __name__ == "__main__":
    unittest.main()
