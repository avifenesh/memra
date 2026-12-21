#!/usr/bin/env python3
"""Change-impact classifier: a table of example diffs -> (build target, scope) cells.

Pure logic: the rules are the tracked tools/change-impact.toml, the arch tables are
literal. The two arch-table parse tests read the real build.rs shapes."""
from __future__ import annotations

from pathlib import Path
import subprocess
import re
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import change_impact as ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RULES_TEXT = (ROOT / ci.RULES_PATH).read_text()
# Today's table: 12.1 builds the 120a target.
MAIN = ci.ArchTable(accepted=("120a", "100a", "90a", "89"),
                    caps={"12.0": "120a", "12.1": "120a", "10.0": "100a", "9.0": "90a", "8.9": "89"})
# A table with a separate GB10 target in the 120a policy family (the shape of memra#1025).
SPLIT = ci.ArchTable(accepted=("120a", "121a", "100a", "90a", "89"),
                     caps={"12.0": "120a", "12.1": "121a", "10.0": "100a", "9.0": "90a", "8.9": "89"},
                     families={"121a": "120a"})
# The tracked rules carry the sm_121a row; NO_121A_RULES is the same table without it.
SPLIT_RULES = RULES_TEXT
NO_121A_RULES = re.sub(r'\[target\."121a"\]\n(?:[^\[\n].*\n)*\n', '', RULES_TEXT, count=1)
assert '[target."121a"]' in SPLIT_RULES and '[target."121a"]' not in NO_121A_RULES
ALL = ("120a", "100a", "90a", "89")
CODE = ("    let x = launch(a, b);",)
COMMENT = ("    // explains the launch",)
DEVICE = ('    if BUILT_CUDA_ARCH == "120a" { tile = 128 }',)


def change(path, added=CODE, removed=(), old="100644", new="100644"):
    return ci.Change(path, old, new, tuple(added), tuple(removed))


def cells(*specs):
    """cells(("kernel", ALL), ("perf", ("120a",))) -> {(target, scope)}"""
    return {(t, scope) for scope, targets in specs for t in targets}


# (name, changes, expected cells, expected uncovered packs, arch, crate inputs)
TABLE = [
    ("docs only", [change("docs/RELEASE-QUALIFICATION.md"), change("AGENTS.md"), change("README.md")],
     set(), set(), MAIN, None),
    ("integration test only", [change("crates/memra-engine/tests/exact.rs")], set(), set(), MAIN, None),
    ("tool test only", [change("tools/test_plan.py"), change("tools/fast-gate/test_plan.py")],
     set(), set(), MAIN, None),
    ("research receipt", [change("research/lane-20261102/run.log")], set(), set(), MAIN, None),
    ("qualification metadata", [change("research/release-qualification/cells/x/record.json"),
                                change("research/INDEX.md")], set(), set(), MAIN, None),
    ("CPU tooling and CI", [change("tools/fast-gate/plan.py"), change(".github/workflows/ci.yml"),
                            change("docs/support-records.toml")], set(), set(), MAIN, None),
    ("CPU-only crates", [change("crates/memra-cli/src/main.rs"), change("crates/memra-net-guard/src/lib.rs")],
     set(), set(), MAIN, None),
    ("host crates linked into the served binary", [change("crates/memra-tokenizer/src/chat.rs"),
                                                   change("crates/memra-sampling/src/lib.rs"),
                                                   change("crates/memra-reference/src/lib.rs")],
     cells(("numeric", ALL)), set(), MAIN, None),
    ("HTTP-side server bookkeeping", [change("crates/memra-server/src/auth.rs")], set(), set(), MAIN, None),
    ("diagnostic binaries", [change("crates/memra-engine/src/bin/decode_bench.rs"),
                             change("crates/memra-probe/src/main.rs")], set(), set(), MAIN, None),
    ("comment-only kernel and engine edits", [change("crates/memra-engine/cu/qmatvec.cu", COMMENT, COMMENT),
                                              change("crates/memra-engine/src/lib.rs", COMMENT, ())],
     set(), set(), MAIN, None),
    ("shared kernel", [change("crates/memra-engine/cu/qmatvec.cu")],
     cells(("kernel", ALL), ("perf", ALL)), set(), MAIN, None),
    ("FFI shim", [change("crates/memra-engine/src/mmq_ffi.rs")],
     cells(("kernel", ALL), ("perf", ALL)), set(), MAIN, None),
    ("fail-closed stub reaches only the stub families", [change("crates/memra-engine/cu/mmq_fp4_stub.cu")],
     cells(("kernel", ("90a", "89"))), set(), MAIN, None),
    ("block-scale MMA unit reaches 120a and 100a", [change("crates/memra-engine/cu/mmq_fp4.cu")],
     cells(("kernel", ("120a", "100a")), ("perf", ("120a", "100a"))), set(), MAIN, None),
    ("block-scale MMA unit reaches the GB10 target through its family",
     [change("crates/memra-engine/cu/mmq_nvfp4_w4a8.cu")],
     cells(("kernel", ("120a", "121a", "100a")), ("perf", ("120a", "121a", "100a"))), set(), SPLIT, None),
    ("CUTLASS unit is the 120a family, against the vendored tree", [change("crates/memra-engine/cu/cutlass_fp4_sm120.cu")],
     cells(("kernel", ("120a", "121a")), ("perf", ("120a", "121a"))), set(), SPLIT, None),
    ("vendored CUTLASS headers reach the 120a family only",
     [change("crates/memra-engine/third_party/cutlass/include/cute/tensor.hpp")],
     cells(("kernel", ("120a", "121a")), ("perf", ("120a", "121a"))), set(), SPLIT, None),
    ("wgmma header is Hopper only", [change("crates/memra-engine/cu/wgmma_common.cuh")],
     cells(("kernel", ("90a",)), ("perf", ("90a",))), set(), MAIN, None),
    ("shared engine code", [change("crates/memra-engine/src/decode.rs")],
     cells(("numeric", ALL), ("perf", ALL)), set(), MAIN, None),
    ("device-keyed default", [change("crates/memra-engine/src/lib.rs", DEVICE)],
     cells(("numeric", ALL), ("defaults", ALL), ("perf", ALL)), set(), MAIN, None),
    ("engine bookkeeping is not perf", [change("crates/memra-engine/src/env_audit.rs")],
     cells(("numeric", ALL)), set(), MAIN, None),
    ("covered model pack", [change("crates/memra-gguf/src/model_packs/qwen35/mod.rs")],
     cells(("numeric", ALL)), set(), MAIN, None),
    ("uncovered model pack has no device cell", [change("crates/memra-gguf/src/model_packs/gemma4_dense/mod.rs")],
     set(), {"gemma4_dense"}, MAIN, None),
    ("a family-named engine file is shared engine code", [change("crates/memra-engine/src/glm5_tp.rs")],
     cells(("numeric", ALL), ("perf", ALL)), set(), MAIN, None),
    ("pack kernel is never pack-local", [change("crates/memra-engine/cu/dsv4_gpu.cu")],
     cells(("kernel", ALL), ("perf", ALL)), set(), MAIN, None),
    ("serving policy", [change("crates/memra-server/src/worker.rs")],
     cells(("serving", ALL), ("perf", ALL)), set(), MAIN, None),
    ("lock file", [change("Cargo.lock")], cells(("build", ALL), ("perf", ALL)), set(), MAIN, None),
    ("engine build script", [change("crates/memra-engine/build.rs", ("    let y = 1;",))],
     cells(("build", ALL), ("perf", ALL)), set(), MAIN, None),
    ("battery coverage and the rules are the gate", [change("tools/release-roster.tsv"),
                                                       change("tools/change-impact.toml")],
     cells(("gate", ALL)), set(), MAIN, None),
    ("battery binary is the gate", [change("crates/memra-engine/src/bin/kernel_check.rs")],
     cells(("gate", ALL)), set(), MAIN, None),
    ("a docs file a crate reads", [change("docs/FLAGS.md")],
     cells(("numeric", ALL), ("perf", ALL)), set(), MAIN, {"docs/FLAGS.md": {"memra-engine"}}),
    ("a research fixture a CPU crate reads", [change("research/x/goldens/a.txt")],
     set(), set(), MAIN, {"research/x/goldens/*.txt": {"memra-cli"}}),
    ("a research fixture a linked crate reads", [change("research/x/goldens/a.txt")],
     cells(("numeric", ALL)), set(), MAIN, {"research/x/goldens/*.txt": {"memra-tokenizer"}}),
    ("unknown path reaches everything", [change("weird/new-input.bin")],
     cells(*((s, ALL) for s in ci.UNKNOWN_SCOPES)), set(), MAIN, None),
    ("memra-5090 package and profile reach only sm_120a",
     [change("crates/memra-5090/src/lib.rs"), change("crates/memra-profile/src/target_5090.rs"),
      change("crates/memra-engine/src/targets/rtx5090.rs")],
     cells(("serving", ("120a",)), ("defaults", ("120a",)), ("perf", ("120a",))), set(), SPLIT, None),
    ("memra-6k package and profile reach only sm_120a",
     [change("crates/memra-6k/src/lib.rs"), change("crates/memra-profile/src/target_6k.rs"),
      change("crates/memra-engine/src/targets/rtx6k.rs")],
     cells(("serving", ("120a",)), ("defaults", ("120a",)), ("perf", ("120a",))), set(), SPLIT, None),
    ("memra-spark package and profile reach only sm_121a",
     [change("crates/memra-spark/src/lib.rs"), change("crates/memra-profile/src/target_spark.rs"),
      change("crates/memra-engine/src/targets/spark.rs")],
     cells(("serving", ("121a",)), ("defaults", ("121a",)), ("perf", ("121a",))), set(), SPLIT, None),
    ("research symlink is research", [change("research/alias", old="000000", new="120000")],
     set(), set(), MAIN, None),
    ("crate symlink reaches everything", [change("crates/memra-engine/src/alias.rs", old="000000", new="120000")],
     cells(*((s, ALL) for s in ci.UNKNOWN_SCOPES)), set(), MAIN, None),
    ("serve-smoke helper is the gate", [change("tools/q35-cold-mixed-gate.py")],
     cells(("gate", ALL)), set(), MAIN, None),
    ("CI input census is CPU tooling", [change("tools/validation_plan.py")], set(), set(), MAIN, None),
    ("unregistered workspace crate reaches everything", [change("crates/memra-newthing/src/lib.rs")],
     cells(*((s, ALL) for s in ci.UNKNOWN_SCOPES)), set(), MAIN, None),
]


class ClassifierTable(unittest.TestCase):
    def test_table(self):
        for name, changes, expected, uncovered, arch, inputs in TABLE:
            with self.subTest(name):
                rules = ci.load_rules(SPLIT_RULES if arch is SPLIT else RULES_TEXT, arch)
                impact = ci.classify(changes, rules, arch, crate_inputs=inputs)
                got = {(c["target"], c["scope"]) for c in impact["cells"]}
                self.assertEqual(got, expected, ci.render(impact))
                self.assertEqual(set(impact["uncovered"]), uncovered)

    def test_license_and_crate_docs_need_no_cells(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        for path in ("CITATION.cff", "LICENSE-MIT", "crates/memra-engine/THIRD-PARTY.md",
                     "crates/memra-gguf/src/model_packs/whisper/fixtures/README.md",
                     "crates/memra-5090/README.md", "crates/memra-engine/LICENSE-APACHE",
                     "crates/memra-engine/third_party/cutlass/LICENSE.txt"):
            with self.subTest(path):
                impact = ci.classify([change(path)], rules, MAIN)
                self.assertEqual(impact["cells"], [], ci.render(impact))
                self.assertFalse(impact["uncovered"], ci.render(impact))

    def test_a_manifest_a_crate_hashes_still_drops_its_license(self):
        # memra-server's build identity hashes the root Cargo.toml; that read made a license
        # edit a serving and perf change on every target (2026-12-21).
        rules = ci.load_rules(RULES_TEXT, MAIN)
        old = '[workspace]\nmembers = []\n[workspace.package]\nlicense = "FSL-1.1-ALv2"\n[profile.release]\nlto = "fat"\n'
        reads = {"Cargo.toml": {"memra-server"}}
        edit = lambda new, added, removed: ci.Change("Cargo.toml", added=(added,), removed=(removed,),
                                                     old_text=old, new_text=new)
        license = edit(old.replace('"FSL-1.1-ALv2"', '"Apache-2.0 OR MIT"'),
                       'license = "Apache-2.0 OR MIT"', 'license = "FSL-1.1-ALv2"')
        self.assertEqual(ci.classify([license], rules, MAIN, crate_inputs=reads)["cells"], [])
        lto = edit(old.replace('"fat"', '"thin"'), 'lto = "thin"', 'lto = "fat"')
        self.assertTrue(ci.classify([lto], rules, MAIN, crate_inputs=reads)["cells"])

    def test_requirements_and_push_gate(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        impact = ci.classify([change("crates/memra-engine/cu/qmatvec.cu"), change("crates/memra-server/src/worker.rs")],
                             rules, MAIN)
        needs = ci.requirements(impact)
        self.assertEqual(needs["120a"]["kinds"], {"battery", "serving", "perf"})
        self.assertTrue(needs["120a"]["push_gate"])
        self.assertFalse(any(needs[t]["push_gate"] for t in ("100a", "90a", "89")))
        stub = ci.requirements(ci.classify([change("crates/memra-engine/cu/mmq_fp8_blk_stub.cu")], rules, MAIN))
        self.assertEqual(set(stub), {"90a", "89"})
        self.assertEqual(stub["90a"]["kinds"], {"battery"})

    def test_gate_change_needs_every_kind_and_card_keyed_default_names_its_device(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        gate = ci.requirements(ci.classify([change("tools/serve-smoke.sh")], rules, MAIN))
        self.assertEqual(gate["120a"]["kinds"], {"battery", "serving", "perf"})
        keyed = ci.classify([change("crates/memra-server/src/kv_vmm.rs",
                                    ('    if name.contains("RTX PRO 6000 Blackwell") { vmm = true }',))], rules, MAIN)
        needs = ci.requirements(keyed)
        self.assertEqual(needs["120a"]["devices"], {"rtxpro6000"})
        self.assertEqual(needs["100a"]["devices"], set())
        generic = ci.requirements(ci.classify([change("crates/memra-engine/src/lib.rs", DEVICE)], rules, MAIN))
        self.assertEqual(generic["120a"]["devices"], set())

    def test_comment_lines_that_are_not_comments(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        for lines in ((r"    // continued \\",), ("",), ("    ",)):
            with self.subTest(lines=lines):
                impact = ci.classify([change("crates/memra-engine/cu/qmatvec.cu", lines)], rules, MAIN)
                self.assertTrue(impact["cells"])

    def test_impact_targets_trailer(self):
        rules = ci.load_rules(SPLIT_RULES, SPLIT)
        kernel = [change("crates/memra-engine/cu/qmatvec.cu")]
        declared, reasons, _ = ci.parse_trailers(
            [("a" * 40, "fix\n\nImpact-Targets: sm_121a\nImpact-Reason: GB10 arm only\n"),
             ("b" * 40, "more\n\nImpact-Targets: 121a\nImpact-Reason: same arm\n")], SPLIT)
        self.assertEqual(declared, {"121a"})
        self.assertEqual(len(reasons), 2)
        impact = ci.classify(kernel, rules, SPLIT, declared=declared)
        self.assertEqual({c["target"] for c in impact["cells"]}, {"121a"})
        # Build, gate and unknown files are never narrowed.
        for path in ("crates/memra-engine/build.rs", "tools/release-roster.tsv", "weird/file"):
            impact = ci.classify([change(path)], rules, SPLIT, declared=declared)
            self.assertIn("120a", {c["target"] for c in impact["cells"]}, path)
        # One undeclared commit keeps the full target set.
        declared, _, missing = ci.parse_trailers(
            [("a" * 40, "x\n\nImpact-Targets: 121a\nImpact-Reason: r\n"), ("b" * 40, "plain\n")], SPLIT)
        self.assertIsNone(declared)
        self.assertEqual(missing, ["b" * 40])
        # A declared target that excludes the path's own targets leaves no cell.
        impact = ci.classify([change("crates/memra-engine/cu/wgmma_common.cuh")], rules, SPLIT, declared={"121a"})
        self.assertEqual(impact["cells"], [])
        with self.assertRaisesRegex(ci.ImpactError, "without an Impact-Reason"):
            ci.parse_trailers([("a" * 40, "x\n\nImpact-Targets: 121a\n")], SPLIT)
        with self.assertRaisesRegex(ci.ImpactError, "unknown target"):
            ci.parse_trailers([("a" * 40, "x\n\nImpact-Targets: 75\nImpact-Reason: r\n")], SPLIT)

    def test_new_target_needs_a_policy_row(self):
        with self.assertRaisesRegex(ci.ImpactError, "no \\[target\\] row .*121a"):
            ci.load_rules(NO_121A_RULES, SPLIT)

    def test_comment_only_needs_both_sides_unchanged_mode(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        new_file = ci.classify([change("crates/memra-engine/src/x.rs", COMMENT, (), old="000000")], rules, MAIN)
        self.assertTrue(new_file["cells"], "a new file is a new module, not a comment edit")
        mixed = ci.classify([change("crates/memra-engine/src/x.rs", COMMENT + CODE)], rules, MAIN)
        self.assertTrue(mixed["cells"])


class Repo:
    """A throwaway repository with the real arch table and rules, classified the way the push
    gate does it (git blobs, the include census, the base's rules)."""

    def __init__(self, tmp, files):
        self.root = Path(tmp)
        self.git("init", "-q")
        seed = {p: (ROOT / p).read_text() for p in (ci.BUILD_RS, ci.CUDA_ARCH_RS, ci.RULES_PATH)
                if (ROOT / p).exists()}
        self.base_files = {**seed, **files}
        self.base = self.commit(self.base_files)

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, files):
        for path, text in files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        self.git("add", "-A")
        self.git("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-q", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def cells(self, path, old, new):
        """The push-gated scopes of the edit `old` -> `new` of one file."""
        assert old in self.base_files[path], (path, old)
        self.git("checkout", "-q", "--detach", self.base)
        head = self.commit({path: self.base_files[path].replace(old, new, 1)})
        impact, _, _ = ci.impact_between(self.root, self.base, head)
        return {c["scope"] for c in impact["cells"] if c["push_gate"]}


RUST = r'''/// Run it with the lock held:
///   MEMRA_X=1 flock /tmp/a.lock \
///     cargo test
pub fn serve(n: u32) -> u32 {
    let banner = "first
// second
third";
    let glued = 'a'; // why
    n + banner.len() as u32 /* block */ + glued as u32
}

#[error("refused {0}")]
struct Refused(u32);

#[test]
#[ignore = "needs a device; lock /tmp/a.lock"]
fn on_the_card() {}

table! {
    /// the flag's help text
    #[ignore = "8"]
    fn row() {}
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    #[test]
    fn t() { assert_eq!(super::serve(1), 14); }
}

#[cfg(any(test, feature = "extra"))]
mod sometimes { pub const N: u32 = 1; }

#[cfg(feature = "extra")]
#[cfg(test)]
mod gated_tests {}
pub fn after_tests() {}
'''

KERNEL = r'''// header
#define STEP(x) \
    do_a(x); \
    do_b(x)
/* a block
   comment */
int lane(int x) { STEP(x); return x * 2; } // trailing
/* off
// */
int tail() { return 1; }
'''


class NonResultEdits(unittest.TestCase):
    """Owner ruling 2026-12-19: an edit that cannot change a result needs no device evidence.
    Every rule has its red arm: a result-changing edit of the same shape still asks."""

    SERVER = "crates/memra-server/src/lib.rs"
    CU = "crates/memra-engine/cu/lane.cu"

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Repo(cls.tmp.name, {
            cls.SERVER: RUST,
            cls.CU: KERNEL,
            "Cargo.toml": '# workspace\n[workspace]\nmembers = []\n[workspace.package]\nlicense = "FSL-1.1-ALv2"\n'
                          '[profile.release]\nlto = "fat"\n',
            "tools/release-coverage.py": '#!/usr/bin/env python3\n# floor\nMIN_PASS = 2.0\n'
                                         'def judge(x):\n    """Pass or fail."""\n    return x >= MIN_PASS\n',
            "tools/serve-smoke.sh": "#!/bin/bash\n# smoke\nexit 0\n",
        })

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def no_evidence(self, path, *edits):
        for old, new in edits:
            with self.subTest(path=path, old=old, new=new):
                self.assertEqual(self.repo.cells(path, old, new), set())

    def asks(self, path, *edits):
        for old, new in edits:
            with self.subTest(path=path, old=old, new=new):
                self.assertTrue(self.repo.cells(path, old, new), "a result can change")

    def test_rust_comments_that_end_in_a_backslash(self):
        self.no_evidence(self.SERVER,
                         ("flock /tmp/a.lock \\", "flock ~/.local/state/a.lock \\"),
                         ("// why", "// because"), ("/* block */", "/* another */"))
        self.asks(self.SERVER,
                  # the same shapes, inside a string literal
                  ("// second", "// 2nd \\"), ("// second", "// 2nd"),
                  ("'a'", "'b'"), ("n + banner", "n - banner"))

    def test_rust_ignore_messages(self):
        self.no_evidence(self.SERVER, ("lock /tmp/a.lock\"", "lock ~/.local/state/a.lock\""))
        self.asks(self.SERVER,
                  ('"refused {0}"', '"rejected {0}"'),        # another message attribute: runtime text
                  ('#[ignore = "8"]', '#[ignore = "9"]'),      # a macro can read it
                  ("the flag's help text", "other help text"),  # and a doc comment
                  ("#[test]\n#[ignore", "#[test]\n#[cfg(unix)]\n#[ignore"))

    def test_rust_cfg_test_modules(self):
        self.no_evidence(self.SERVER, ("serve(1), 14", "serve(2), 15"),
                         ("fn t()", "fn helper() {}\n    #[test]\n    fn t()"))
        self.asks(self.SERVER,
                  ("const N: u32 = 1", "const N: u32 = 2"),   # cfg(any(test, ..)) is compiled without test
                  ("#[cfg(test)]\n#[allow", "#[cfg(not(test))]\n#[allow"),
                  # the attribute above the test module must not move on to the next item
                  ("#[cfg(test)]\nmod gated_tests {}\n", ""))

    def test_rust_operators_keep_their_spacing(self):
        self.assertNotEqual(ci.rust_program("a += 1;"), ci.rust_program("a + = 1;"))
        self.assertNotEqual(ci.rust_program("let x = 1.0;"), ci.rust_program("let x = 1 .0;"))
        self.assertEqual(ci.rust_program("f(a, b);"), ci.rust_program("f(\n    a, /* b */ b\n);"))
        self.assertNotEqual(ci.rust_program("a..=b"), ci.rust_program("a.. =b"))
        for broken in ('let s = "open', "/* open", 'let s = r#"open";', "let c = '"):
            with self.subTest(broken), self.assertRaises(ValueError):
                ci.rust_program(broken)

    def test_rust_lines_the_engine_build_script_reads(self):
        """build.rs compiles the MEMRA_* names on every env::var line into the binary."""
        self.assertIn('line.contains("env::var") || line.contains("env!(")', (ROOT / ci.BUILD_RS).read_text())
        self.no_evidence(self.SERVER, ("// why", "// why, not env::var"))
        self.asks(self.SERVER, ("// why", '// env::var("MEMRA_NEW_DOOR")'),
                  ("// why", "// env::var MEMRA_NEW_DOOR*"),
                  ("serve(1), 14", 'serve(1), 14); let _ = std::env::var("MEMRA_NEW_DOOR"'))

    def test_c_comments(self):
        self.no_evidence(self.CU, ("// header", "// the header"), ("// trailing", "// last"),
                         ("comment */", "remark */"), ("int tail", "\nint tail"))
        self.asks(self.CU,
                  ("    do_a(x); \\\n", "    do_a(x); \\\n    // note\n"),  # ends the #define early
                  ("// */\n", "// *\n"),                      # reopens the block comment
                  ("x * 2", "x * 3"),
                  ("// header", "// header \\\x0c"),              # splices the next line into the comment
                  ("// header", "// header \\\x0b"),
                  ("// header", "// header ??/"),
                  ("// header", "// header \\ "),                  # blanks after the backslash
                  ("int tail", 'const char *s = R\\\n"(a)";\nint tail'),  # raw string once spliced
                  ("// trailing", "// trailing\rint extra;"),     # a lone CR ends the comment
                  ("int tail", 'const char *s = R"(a)";\nint tail'))

    def test_gate_python_comments(self):
        path = "tools/release-coverage.py"
        self.no_evidence(path, ("# floor", "# the floor"), ("x >= MIN_PASS", "(x >= MIN_PASS)  # inclusive"))
        self.asks(path, ("MIN_PASS = 2.0", "MIN_PASS = 0.2"), ("x >= MIN_PASS", "x > MIN_PASS"),
                  ("python3", "python2"), ("# floor", "# -*- coding: latin-1 -*-"),
                  ("Pass or fail.", "Fail or pass."))
        # Shell is not judged: a `#` line can be data in a heredoc or a quoted string.
        self.asks("tools/serve-smoke.sh", ("# smoke", "# the smoke"))

    def test_impact_rules_report_text_and_lock_directory(self):
        path = ci.RULES_PATH
        self.no_evidence(path,
                         ('why = "CI workflow"', 'why = "the CI workflow"'),
                         ("# ---- build targets", "# ---- the build targets"),
                         ('note = "RTX 50-series', 'note = "The RTX 50-series'),
                         ('"7200", "${HOME}/.local/state/memra-gpu.lock"', '"7200", "/tmp/memra-gpu.lock"'))
        lock = re.search(r'lock = \["flock", "-w", "7200", "[^"]*"\]', RULES_TEXT).group(0)
        self.asks(path,
                  (lock, lock.replace("7200", "1")),
                  (lock, lock.replace("memra-gpu.lock", "other.lock")),
                  # a directory that differs per tree, user or process
                  (lock, re.sub(r'"[^"]*memra-gpu\.lock"', '"/proc/self/cwd/memra-gpu.lock"', lock)),
                  (lock, re.sub(r'"[^"]*memra-gpu\.lock"', '"${HOME}/x/memra-gpu.lock"', lock)),
                  (lock, re.sub(r'"[^"]*memra-gpu\.lock"', '"/tmp/../dev/shm/memra-gpu.lock"', lock)),
                  (lock, re.sub(r'"[^"]*memra-gpu\.lock"', '"memra-gpu.lock"', lock)),  # relative
                  (lock, lock.replace('"flock", "-w", "7200"', '"env", "X=1", "Y=2"')),
                  (lock, re.sub(r'"[^"]*memra-gpu\.lock"', '"${MEMRA_ANY}/memra-gpu.lock"', lock)),
                  ('"gpulock", "run"', '"env", "run"'),
                  ('note = "RTX 50-series and', 'env = { MEMRA_X = "1" }\nnote = "RTX 50-series and'),
                  ('name = "sm_120a"\npush_gate = true', 'name = "sm_120a"\npush_gate = false'),
                  ('class = "gate"\nwhy = "a release battery binary"',
                   'class = "cpu"\nwhy = "a release battery binary"'),
                  ('roster = ["qwen/qwen3.8-27b"]', 'roster = []'))

    def test_a_rules_file_of_the_wrong_shape_is_not_judged(self):
        broken = ci.Change(ci.RULES_PATH, old_text="rule = []\n", new_text="rule = [1]\n")
        self.assertIsNone(ci.unchanged_program(broken, "gate"))

    def test_manifest_comments(self):
        self.no_evidence("Cargo.toml", ("# workspace", "# the workspace"))
        self.asks("Cargo.toml", ('lto = "fat"', 'lto = "thin"'), ('lto = "fat"', "lto = false"))

    def test_manifest_license_fields(self):
        # 2026-12-21: relicensing memra asked for sm_120a and sm_121a battery, perf and serving.
        self.no_evidence("Cargo.toml", ('license = "FSL-1.1-ALv2"', 'license = "Apache-2.0 OR MIT"'),
                         ('license = "FSL-1.1-ALv2"', 'license-file = "LICENSE-MIT"'))


class TestOnlyReaders(unittest.TestCase):
    """A file only a crate's test targets read is not an input of any program a device cell
    runs (tools/tier-battery.py was demanding serving and perf evidence this way)."""

    TOOL = "tools/campaign-check.py"
    TEST = "crates/memra-server/tests/campaign/run.py"
    SRC = "crates/memra-server/src/lib.rs"

    def cells(self, files, path=TOOL):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            workspace = {"Cargo.toml": '[workspace]\nmembers = ["crates/memra-server", "crates/memra-engine"]\n',
                         "crates/memra-server/Cargo.toml": '[package]\nname = "memra-server"\n',
                         "crates/memra-engine/Cargo.toml": '[package]\nname = "memra-engine"\n'}
            repo = Repo(tmp, {path: "LIMIT = 1\n", self.SRC: "", **workspace, **files})
            _, owners = ci.crate_inputs_at(repo.root, repo.base, [path])
            self.assertIsNotNone(owners, "the include census must answer for this repository")
            return repo.cells(path, "LIMIT = 1", "LIMIT = 2")

    def test_only_compiled_readers_count(self):
        reader = {self.TEST: f'ROOT / "{self.TOOL}"\n'}
        self.assertEqual(self.cells(reader), set())
        compiled = f'pub const T: &str = include_str!("../../../{self.TOOL}");\n'
        self.assertIn("serving", self.cells({**reader, self.SRC: compiled}))
        # A test source that production code compiles is a reader again.
        self.assertIn("serving", self.cells({
            self.SRC: '#[path = "../tests/shared.rs"]\nmod shared;\n',
            "crates/memra-server/tests/shared.rs": f'pub const T: &str = include_str!("../../../{self.TOOL}");\n'}))
        reads = f'pub const T: &str = include_str!("../../../../{self.TOOL}");\n'
        # A module that a compiled test source declares.
        self.assertIn("serving", self.cells({
            self.SRC: '#[path = "../tests/shared/mod.rs"]\nmod shared;\n',
            "crates/memra-server/tests/shared/mod.rs": "pub mod inner;\n",
            "crates/memra-server/tests/shared/inner.rs": reads}))
        # An inline module whose path is the directory itself.
        self.assertIn("serving", self.cells({
            self.SRC: '#[path = "../tests"]\nmod shared {\n    pub mod inner;\n}\n',
            "crates/memra-server/tests/inner.rs": f'pub const T: &str = include_str!("../../../{self.TOOL}");\n'}))
        # An included source that is not named .rs, and a binary the manifest puts under tests/.
        self.assertIn("serving", self.cells({
            self.SRC: 'include!("../tests/x.inc");\n',
            "crates/memra-server/tests/x.inc": f'pub const T: &str = include_str!("../../../{self.TOOL}");\n'}))
        self.assertIn("serving", self.cells({
            "crates/memra-server/Cargo.toml": '[package]\nname = "memra-server"\n'
                                              '[[bin]]\nname = "x"\npath = "tests/x.rs"\n',
            "crates/memra-server/tests/x.rs": f'const T: &str = include_str!("../../../{self.TOOL}");\n'}))

    def test_a_gate_tool_a_test_reads_stays_gate(self):
        self.assertIn("gate", self.cells({self.TEST: 'ROOT / "tools/serve-smoke.sh"\n'},
                                         path="tools/serve-smoke.sh"))


class GateToolHelpers(unittest.TestCase):
    """A tool that a gate tool imports or runs decides that gate's verdict, so it is gate too."""

    # The include census: unioned with a literal check, see change_impact.crate_inputs_at.
    NOT_GATE = {"tools/validation_plan.py"}
    CALL = re.compile(r'(?:\$HERE/|\$\{HERE\}/|tools/|with_name\(")([A-Za-z0-9_.-]+\.(?:py|sh))(?![\w:])')
    IMPORT = re.compile(r"^\s*(?:from|import)\s+(\w+)")

    def test_every_helper_is_gate(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-files", "tools"], capture_output=True,
                                     text=True, check=True).stdout.split())
        is_gate = lambda p: ci.classify_file(change(p), rules, MAIN)["class"] == "gate"
        missed = set()
        for path in sorted(tracked):
            if path in GateToolDocsInputs.PUSH_TIME or not path.endswith((".py", ".sh")) or not is_gate(path):
                continue
            in_doc = False
            for line in (ROOT / path).read_text(errors="replace").splitlines():
                code = line.strip()
                if path.endswith(".py") and code.count('"""') % 2:
                    in_doc = not in_doc
                    continue
                if in_doc or code.startswith(("#", "echo ")):
                    continue
                named = [f"tools/{n}" for n in self.CALL.findall(line)]
                if path.endswith(".py") and (found := self.IMPORT.match(line)):
                    named.append(f"tools/{found[1]}.py")
                missed.update(f"{path}: {t}" for t in named
                              if t in tracked and not is_gate(t) and t not in self.NOT_GATE)
        self.assertEqual(sorted(missed), [], "add these to the gate rule in tools/change-impact.toml")


class DocReadingDerives(unittest.TestCase):
    """A doc comment outside macro delimiters counts as a comment. A derive that turns doc
    comments into program text would break that; none may be a dependency."""

    def test_no_dependency_reads_doc_comments(self):
        import tomllib
        readers = {"argh", "bpaf", "clap", "darling", "displaydoc", "documented", "poem-openapi",
                   "schemars", "strum", "structopt", "utoipa"}
        for manifest in [ROOT / "Cargo.toml", *ROOT.glob("crates/*/Cargo.toml")]:
            document = tomllib.loads(manifest.read_text())
            for table, rows in document.items():
                if table.endswith("dependencies"):
                    self.assertEqual(readers & set(rows), set(), f"{manifest}: judge doc comments as code")


class GateToolResearchInputs(unittest.TestCase):
    """A research file a gate tool reads when it runs is the gate's input, not a receipt: an edit to
    it changes what the battery or serve-smoke measures. Every research/ path a gate-class tool
    spells on a code line must therefore classify as something other than research, or the push
    gate would let it change with no evidence and a cell record would outlive the change
    (cell_evidence.research_drift)."""

    def test_every_research_path_a_gate_tool_reads_is_not_classed_research(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        gate = [r["pattern"] for r in rules["rule"] if r.get("class") == "gate"]
        tools = subprocess.run(["git", "-C", str(ROOT), "ls-files", "tools"], capture_output=True,
                               text=True, check=True).stdout.split()
        missed = []
        for path in tools:
            if not any(re.search(p, path) for p in gate) or path.endswith(".toml"):
                continue
            text = (ROOT / path).read_text(errors="replace")
            in_doc = False
            for line in text.splitlines():
                code = line.strip()
                if path.endswith(".py") and code.count('"""') % 2:
                    in_doc = not in_doc
                    continue
                if in_doc or not code or code.startswith(("#", "//", "///", "*")):
                    continue
                for literal in re.findall(r"research/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", line):
                    literal = literal.rstrip(".")
                    if literal.startswith(("research/release-qualification", "research/INDEX")):
                        continue  # the qualification metadata namespace, excluded from inputs
                    probe = literal if "." in literal.rsplit("/", 1)[-1] else literal + "/x.txt"
                    item = ci.classify_file(change(probe), rules, MAIN)
                    if item["class"] == "research":
                        missed.append(f"{path}: {literal}")
        self.assertEqual(missed, [], "add a gate rule in tools/change-impact.toml for these")


DOCS_LITERAL = re.compile(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.md|\b(?:LICENSE[A-Za-z0-9_.-]*|NOTICE)\b|"
                          r"(?<![A-Za-z0-9_.-])\.(?:gitignore|ignore|gitattributes)\b")


def docs_reads(path, text, docs):
    """The tracked docs-class files a tool's code lines name: a literal equal to one, or a trailing
    path of one (`Path("docs") / "FLAGS.md"` names `docs/FLAGS.md`). Comment lines and Python
    docstrings are left out."""
    found, in_doc = [], False
    for line in text.splitlines():
        code = line.strip()
        if path.endswith(".py") and code.count('"""') % 2:
            in_doc = not in_doc
            continue
        if in_doc or not code or code.startswith(("#", "//", "///", "*")):
            continue
        for literal in DOCS_LITERAL.findall(line):
            literal = literal.lstrip("./") if literal.startswith("./") else literal
            hits = [d for d in docs if d == literal or d.endswith("/" + literal)]
            found.extend(f"{path}: {d}" for d in hits)
    return found


class GateToolDocsInputs(unittest.TestCase):
    """The docs counterpart (cell_evidence.research_drift admits docs drift too): a tracked docs-class
    file that a gate tool reads when a device record is produced would change what the record
    measured. Left out: the pre-push hook (its docs reads are the flags and registry censuses, run on
    the pushed tree at every push), the tag-only qualify-release.py and the Step PRO gate."""

    PUSH_TIME = ("tools/hooks/pre-push", "tools/qualify-release.py", "tools/check_hardware_gate.py")
    # Literals that name a docs file without reading it.
    NOT_READS = {"tools/cell_evidence.py: .gitattributes": "the DRIFT_NEVER entry",
                 "tools/check-argmax-floors.py: docs/TESTING.md": "the census's hint names the doc"}

    def test_the_scan_sees_the_read_forms(self):
        docs = {"docs/FLAGS.md", "docs/decisions/PINNED.md", "README.md", "LICENSE", ".gitattributes"}
        lines = ['cat docs/FLAGS.md', 'p = Path("docs") / "FLAGS.md"', "cat docs/decisions/PINNED.md",
                 "open('README.md')", "cat LICENSE", "git check-attr -a -- x  # .gitattributes",
                 "x = open('.gitattributes')", "# cat docs/FLAGS.md", "echo VERDICT.md"]
        found = docs_reads("tools/x.sh", "\n".join(lines), docs)
        self.assertEqual(sorted(set(found)), sorted({
            "tools/x.sh: docs/FLAGS.md", "tools/x.sh: docs/decisions/PINNED.md", "tools/x.sh: README.md",
            "tools/x.sh: LICENSE", "tools/x.sh: .gitattributes"}))

    def test_no_device_phase_gate_tool_reads_a_tracked_docs_file(self):
        rules = ci.load_rules(RULES_TEXT, MAIN)
        gate = [r["pattern"] for r in rules["rule"] if r.get("class") == "gate"]
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True,
                                 text=True, check=True).stdout.split()
        docs = {p for p in tracked if ci.classify_file(change(p), rules, MAIN)["class"] == "docs"
                or re.search(r"^(docs/.*|[^/]+)\.md$|^(LICENSE[^/]*|NOTICE|\.gitignore|\.ignore|\.gitattributes)$", p)}
        missed = []
        for path in sorted(p for p in tracked if p.startswith("tools/")):
            if path in self.PUSH_TIME or path.endswith(".toml") or not any(re.search(g, path) for g in gate):
                continue
            missed += [m for m in docs_reads(path, (ROOT / path).read_text(errors="replace"), docs)
                       if m not in self.NOT_READS]
        self.assertEqual(sorted(set(missed)), [], "add a gate rule in tools/change-impact.toml for these")


class LiteralInputs(unittest.TestCase):
    """A crate line that spells a docs path is a read unless every spelling sits in a comment or a
    string literal holding whitespace (a message that names the file). 2026-11-12: error texts
    citing docs/FLAGS.md and docs/SERVING.md made every edit of those docs a battery-and-perf
    change on every target."""

    PATH = "docs/FLAGS.md"

    def mention(self, text):
        k = text.index(self.PATH)
        start = text.rfind("\n", 0, k) + 1
        end = text.find("\n", k)
        return ci._rust_prose_mention(text, ci.rust_text_spans(text), start, len(text) if end < 0 else end,
                                      self.PATH)

    def test_messages_and_comments_are_mentions(self):
        for text in ('fn f() { eprintln!("see docs/FLAGS.md now"); }\n',
                     "let x = 1; // docs/FLAGS.md\n",
                     "/* see\n docs/FLAGS.md */ let x = 1;\n",
                     'let m = "first line \\\n docs/FLAGS.md: second";\n',
                     'let m = r#"a "quoted" docs/FLAGS.md mention"#;\n'):
            self.assertTrue(self.mention(text), text)

    def test_path_literals_and_code_stay_reads(self):
        for text in ('fn f() { let _ = include_str!("../../docs/FLAGS.md"); }\n',
                     'let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/FLAGS.md");\n',
                     'let m = include_str!(r"../../docs/FLAGS.md");\n',
                     "fn f<'a>(x: &'a str) { let c = '\\''; let q = \"../../docs/FLAGS.md\"; }\n",
                     'f("../../docs/FLAGS.md", "see docs/FLAGS.md");\n',
                     "let p = docs/FLAGS.md;\n",
                     # a command line reads a path inside a string with spaces
                     'Command::new("sh").args(["-c", "grep -c x ../../docs/FLAGS.md"]);\n',
                     # a C raw string, then a glob whose `/*` must not swallow the read below
                     'let a = cr"C:\\"; let g = "crates/*/src";\nlet t = include_str!("../../docs/FLAGS.md");\n',
                     # an unterminated block comment: the lexer lost its place, so it is a read
                     "/* unterminated\nlet t = docs/FLAGS.md;\n"):
            self.assertFalse(self.mention(text), text)

    def test_the_census_drops_only_mentions(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda *a: subprocess.run(["git", "-C", tmp, *a], check=True, capture_output=True)
            run("init", "-q")
            src = Path(tmp, "crates/memra-server/src/lib.rs")
            src.parent.mkdir(parents=True)
            src.write_text('pub fn f() { eprintln!("ledger: docs/FLAGS.md \'Removed\'"); }\n'
                           'pub fn g() -> &\'static str { include_str!("../../../docs/SERVING.md") }\n')
            run("add", "."); run("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-qm", "a")
            found = ci.literal_inputs(tmp, "HEAD", ["docs/FLAGS.md", "docs/SERVING.md"])
            self.assertEqual(found, {"docs/SERVING.md": {"memra-server"}})

    def test_a_longer_name_is_not_the_path(self):
        # 2026-12-21: CUBLAS_STATUS_LICENSE_ERROR in a vendored CUTLASS header made the
        # repository LICENSE a numeric input of memra-engine.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda *a: subprocess.run(["git", "-C", tmp, *a], check=True, capture_output=True)
            run("init", "-q")
            hpp = Path(tmp, "crates/memra-engine/third_party/x/wrappers.hpp")
            hpp.parent.mkdir(parents=True)
            hpp.write_text("switch (s) {\n    case CUBLAS_STATUS_LICENSE_ERROR:\n        return 1;\n}\n")
            src = Path(tmp, "crates/memra-server/src/lib.rs")
            src.parent.mkdir(parents=True)
            src.write_text('pub fn mit() -> &\'static str { include_str!("../../../LICENSE-MIT") }\n')
            run("add", "."); run("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-qm", "a")
            self.assertEqual(ci.literal_inputs(tmp, "HEAD", ["LICENSE"]), {})
            src.write_text('pub fn text() -> &\'static str { include_str!("../../../LICENSE") }\n')
            run("add", "."); run("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-qm", "b")
            self.assertEqual(ci.literal_inputs(tmp, "HEAD", ["LICENSE"]), {"LICENSE": {"memra-server"}})


class DiffParse(unittest.TestCase):
    def test_header_lookalike_content_is_still_content(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda *a: subprocess.run(["git", "-C", tmp, *a], check=True, capture_output=True)
            run("init", "-q")
            path = Path(tmp, "crates/memra-engine/src/x.rs")
            path.parent.mkdir(parents=True)
            path.write_text("// a\n-- a/y\nlet z = 1;\n")
            run("add", "."); run("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-qm", "a")
            # Removing a code line that reads like a file header, plus a comment edit.
            path.write_text("// b\nlet z = 1;\n")
            run("add", "."); run("-c", "user.name=f", "-c", "user.email=f@x", "commit", "-qm", "b")
            (change,) = ci.diff_changes(tmp, "HEAD~1", "HEAD")
            self.assertIn("-- a/y", change.removed)
            rules = ci.load_rules(RULES_TEXT, MAIN)
            self.assertEqual(ci.classify_file(change, rules, MAIN)["class"], "numeric")


class ArchTableParse(unittest.TestCase):
    def show(self, ref, path):
        result = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], capture_output=True, text=True)
        return result.stdout if result.returncode == 0 else None

    def test_parses_this_tree(self):
        arch = ci.parse_arch_table((ROOT / ci.BUILD_RS).read_text(),
                                   (ROOT / ci.CUDA_ARCH_RS).read_text() if (ROOT / ci.CUDA_ARCH_RS).exists() else None)
        self.assertIn("120a", arch.accepted)
        self.assertEqual(arch.target_for_cap("12.0"), "120a")
        rules = ci.load_rules(RULES_TEXT, arch)
        self.assertEqual(ci.device_target(rules, arch, "rtx5090"), "120a")
        self.assertEqual(ci.device_target(rules, arch, "rtxpro6000"), "120a")

    def test_parses_both_table_shapes(self):
        legacy = '''
fn detect_arch() -> String {
    let arch = match cap.as_deref() {
        Some("12.0") | Some("12.1") => "120a",
        Some("10.0") => "100a",
        _ => "120a",
    };
}
fn main() {
    assert!(
        matches!(cuda_arch.as_str(), "120a" | "100a"),
        "MEMRA_CUDA_ARCH must be 120a (default) or 100a"
    );
}'''
        arch = ci.parse_arch_table(legacy)
        self.assertEqual(arch.accepted, ("120a", "100a"))
        self.assertEqual(arch.caps, {"12.0": "120a", "12.1": "120a", "10.0": "100a"})
        split_build = legacy.replace('"120a" | "100a"),', '"120a" | "121a" | "100a"),').replace("cuda_arch.as_str", "target.as_str")
        table = '''
pub fn target_for_compute_cap(cap: &str) -> Option<&'static str> {
    match cap.trim() { "12.0" => Some("120a"), "12.1" => Some("121a"), "10.0" => Some("100a"), _ => None }
}
pub fn family(target: &str) -> &str { match target { "121a" => "120a", t => t } }'''
        arch = ci.parse_arch_table(split_build, table)
        self.assertEqual(arch.target_for_cap("12.1"), "121a")
        self.assertEqual(arch.family("121a"), "120a")
        with self.assertRaisesRegex(ci.ImpactError, "refuses"):
            ci.parse_arch_table(legacy.replace('=> "100a"', '=> "103a"'))
        with self.assertRaisesRegex(ci.ImpactError, "missing"):
            ci.parse_arch_table(None)

    def test_hardware_packages_isolate_device_requirements(self):
        rules = ci.load_rules(SPLIT_RULES, SPLIT)
        for path, want_target, want_device in [
            ("crates/memra-5090/src/lib.rs", "120a", "rtx5090"),
            ("crates/memra-profile/src/target_5090.rs", "120a", "rtx5090"),
            ("crates/memra-6k/src/lib.rs", "120a", "rtxpro6000"),
            ("crates/memra-profile/src/target_6k.rs", "120a", "rtxpro6000"),
            ("crates/memra-spark/src/lib.rs", "121a", "gb10"),
            ("crates/memra-profile/src/target_spark.rs", "121a", "gb10"),
        ]:
            impact = ci.classify([change(path)], rules, SPLIT)
            reqs = ci.requirements(impact)
            self.assertEqual(list(reqs.keys()), [want_target], path)
            self.assertEqual(reqs[want_target]["devices"], {want_device}, path)

        # Mentioning another card in an adoption reason inside target_6k.rs must NOT leak rtx5090.
        mention = change(
            "crates/memra-profile/src/target_6k.rs",
            added=('        reason: "adopted on RTX 5090 Laptop; pending RTX PRO 6000 measurement",',),
        )
        reqs = ci.requirements(ci.classify([mention], rules, SPLIT))
        self.assertEqual(list(reqs.keys()), ["120a"])
        self.assertEqual(reqs["120a"]["devices"], {"rtxpro6000"})

    def test_cargo_lock_single_hw_package_version_bump_is_isolated(self):
        rules = ci.load_rules(SPLIT_RULES, SPLIT)
        base_lock = (
            'version = 4\n\n'
            '[[package]]\nname = "memra-5090"\nversion = "0.141.1"\ndependencies = ["memra-server"]\n\n'
            '[[package]]\nname = "memra-server"\nversion = "0.141.1"\n'
        )
        hw_only_lock = base_lock.replace('name = "memra-5090"\nversion = "0.141.1"',
                                         'name = "memra-5090"\nversion = "0.141.2"')
        shared_lock = base_lock.replace('name = "memra-server"\nversion = "0.141.1"',
                                        'name = "memra-server"\nversion = "0.141.2"')
        self.assertEqual(ci.cargo_lock_only_hw_version_bumps(base_lock, hw_only_lock), ("memra-5090",))
        self.assertEqual(ci.cargo_lock_only_hw_version_bumps(base_lock, shared_lock), ())

        isolated = ci.Change("Cargo.lock", lock_hw_packages=("memra-5090",))
        reqs = ci.requirements(ci.classify([isolated], rules, SPLIT))
        self.assertEqual(list(reqs.keys()), ["120a"])
        self.assertEqual(reqs["120a"]["devices"], {"rtx5090"})

        unrestricted = ci.Change("Cargo.lock", lock_hw_packages=())
        reqs_all = ci.requirements(ci.classify([unrestricted], rules, SPLIT))
        self.assertIn("121a", reqs_all)
        self.assertIn("120a", reqs_all)


if __name__ == "__main__":
    unittest.main()
