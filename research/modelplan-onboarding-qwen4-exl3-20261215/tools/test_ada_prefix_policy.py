"""Tests for prompt isolation, prefix survival, terminal accounting and time attribution."""

from dataclasses import replace
import itertools
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import ada_prefix_policy as policy


def fixture(hits):
    return [None, *(policy.Anchor((.8, .6, .4, .2), (.8, .75, 2 / 3, .5), h, False, True, 2) for h in hits)]


class TestPolicy(unittest.TestCase):
    def test_budget_and_rejection_choose_the_next_anchor(self):
        path = fixture([4, 0, 0, 2, 0, 0, 0])
        steps = policy.walk(path, lambda scores, slots: min(2, len(scores)))
        self.assertEqual([(s.pos, s.end) for s in steps], [(1, 4), (4, 7), (7, 8)])
        self.assertEqual([s.kept for s in steps], [2, 2, 0])
        # Prefix failures move the next decision, rather than merely
        # decrementing an acceptance count at the original boundaries.
        path[1] = replace(path[1], matches=0)
        self.assertEqual([s.pos for s in policy.walk(path, lambda scores, slots: len(scores))], [1, 2, 3, 4, 7])
        for bad in (0, 5, True, 1.5):
            with self.assertRaisesRegex(ValueError, "admission"):
                policy.walk(path, lambda scores, slots, bad=bad: bad)

    def test_history_costs_do_not_leak_short_rows(self):
        with self.assertRaisesRegex(ValueError, "short prompt"):
            policy.cost_model([{i: {"kind": "speed"} for i in range(14)}])
        for invalid in (-1., 0., 1.01, math.nan):
            with self.assertRaisesRegex(ValueError, "confidence"):
                policy.survival([invalid])
        self.assertEqual(policy.prefix(policy.survival([.7, .5, .7]), .35), 2)
        self.assertEqual(policy.prefix(policy.survival([.1, 1., 1.]), .35), 1)

    def test_first_second_and_reuse_are_local_to_a_width(self):
        path = fixture([0] * 6)
        widths = iter([1, 2, 1, 2, 1])
        steps = policy.walk(path, lambda scores, slots: next(widths))
        costs = {(1, 0, False): 11, (1, 1, False): 12, (1, 2, False): 13,
                 (2, 0, False): 21, (2, 1, False): 22, (0, 0, True): 9}
        self.assertEqual(policy.price(steps, costs), 88)
        self.assertEqual(policy.price(steps, costs), 88)

    def test_foresight_matches_exhaustive_choices(self):
        rng = random.Random(4090)
        costs = {(k, phase, full): rng.randint(1, 99)
                 for k, phase, full in itertools.product(range(5), range(3), (False, True))}
        for _ in range(80):
            path = fixture([rng.randrange(5) for _ in range(rng.randrange(1, 10))])

            def enumerate_steps(pos, path=path):
                if pos == len(path):
                    yield []
                    return
                n = min(4, len(path) - pos - 1)
                for width in range(int(n > 0), n + 1):
                    step = policy.Step(pos, n, width, min(width, path[pos].matches))
                    for rest in enumerate_steps(step.end):
                        yield [step, *rest]

            walks = list(enumerate_steps(1))
            fewest = min(map(len, walks))
            self.assertEqual(policy.iteration_floor(path), fewest)
            self.assertEqual(policy.oracle(path, costs), (min(policy.price(x, costs) for x in walks), fewest))

    def test_held_out_prompt_cannot_change_its_predictor(self):
        rng = random.Random(42)
        paths = {i: fixture([rng.randrange(5) for _ in range(48)]) for i in range(8)}
        visits = {i: set(range(1, 48, 2)) for i in paths}
        left, _ = policy.folds(paths, visits)
        paths[3] = fixture([0] * 48)
        visits[3] = {1}
        right, _ = policy.folds(paths, visits)
        self.assertEqual(left[3], right[3])
        self.assertNotEqual(left[0], right[0])
        scores = policy.calibrated([.25, .2], [(0, 1), (10, 1)])
        self.assertEqual(scores[0], scores[1])

    def test_input_identity_and_round_corruption(self):
        file, _ = policy.bind()
        with patch.object(policy, "digest", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "inspect.jsonl"):
                file("tether/ada-inspect/inspect.jsonl")
            with self.assertRaisesRegex(ValueError, "sha256"):
                policy.bind()
        trace = policy.read(file("tether/ada-inspect/inspect.jsonl"))[1]
        steps = policy.walk(policy.anchors(trace), lambda scores, slots: policy.prefix(scores, .35))
        path = Path("ada-1216/verify-graph/0-tether.jsonl")
        row = next(r for r in policy.read(file(str(path))) if r["kind"] == "speed" and r["name"] == trace["name"])
        policy.audit(steps, row)
        for key in ("drafted", "rounds", "accepted", "plain_steps", "guard_stops"):
            spec = row["spec"]
            with self.assertRaisesRegex(ValueError, "counter"):
                policy.audit(steps, dict(row, spec={**spec, key: spec[key] + 1}))
        row["spec"]["round_wall_ms"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "boundary"):
            policy.audit(steps, row)


if __name__ == "__main__":
    unittest.main()
