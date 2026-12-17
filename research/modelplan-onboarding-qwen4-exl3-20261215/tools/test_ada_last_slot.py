"""Adversarial cases for selector replay, including stale drafts and held-out votes."""

import unittest

import ada_last_slot as last
from ada_prefix_policy import Step


def record(scores):
    return dict(q=scores, path=[1, 17, 33, 49], candidates=list(range(64)))


class TestSelector(unittest.TestCase):
    def test_changes_only_the_terminal_proposal_after_admission(self):
        for width in range(1, 5):
            r = record([.99] * width + [.01] * (4 - width))
            for rule in last.POLICIES:
                ids = last.proposal(r, 4, rule, (2, 3), 2, False)
                self.assertEqual(len(ids), width)
                self.assertEqual(list(ids[:-1]), r["path"][:width - 1])
                self.assertIn(ids[-1], r["candidates"][16 * (width - 1):16 * width])
            self.assertEqual(last.proposal(r, 4, "all", (), None, False)[-1], 16 * (width - 1))
        r = record([.35, .1, .9, .9])
        self.assertEqual(last.proposal(r, 4, "low", (), None, False), (1,))
        self.assertEqual(last.proposal(r, 4, "overlap", (), 16, False), (1,))
        self.assertEqual(last.proposal(r, 4, "overlap", (), 2, False), (2,))
        self.assertEqual(last.proposal(r, 3, "one", (), None, True), (1,))

    def test_rejected_slot_or_uncomputed_overlap_is_stale(self):
        r = record([.9] * 4)
        self.assertEqual(last.overlap(r, Step(10, 4, 1, 1), [1, 17]), 32)
        self.assertIsNone(last.overlap(r, Step(10, 4, 1, 1), [1, 18]))
        self.assertIsNone(last.overlap(r, Step(10, 4, 2, 1), [1, 18]))
        self.assertIsNone(last.overlap(r, Step(10, 2, 1, 1), [1, 17]))
        with self.assertRaisesRegex(ValueError, "committed prefix"):
            last.overlap(r, Step(10, 4, 1, 1), [1])

    def test_replay_does_not_credit_a_slot_after_a_mismatch(self):
        row = dict(tokens=[90, 9, 16, 50], inspection=[record([.99] * 4) for _ in range(3)])
        steps, events = last.walk(row, "all")
        self.assertEqual([s.end for s in steps], [2, 3, 4])
        self.assertTrue(events[0].changed and events[0].head_hit)
        self.assertFalse(events[0].reached)
        self.assertIsNone(events[0].outcome)
        self.assertFalse(last.disagreements(events)[2])
        # Changing the first prediction moves past a now unusable inspection.
        row["tokens"] = [90, 0, 16, 50]
        row["inspection"][0] = record([.1] * 4)
        row["inspection"][1] = None
        steps, events = last.walk(row, "one")
        self.assertEqual([s.end for s in steps], [3, 4])
        self.assertEqual(events[0].outcome, "rescue")

    def test_vote_never_sees_held_out_truth_and_ties_keep_the_selector(self):
        a = last.Event(1, 1, True, True, True, False, False, None)
        b = a._replace(head_hit=False, selector_hit=True)
        data = {"a": [a], "b": [b], "c": [a] * 100}
        self.assertEqual(last.fit(data, "c"), ())
        self.assertEqual(last.fit(data, "a"), (1,))
        data["c"] = [b] * 100
        self.assertEqual(last.fit(data, "c"), ())
        self.assertEqual(last.fit(data, "a"), ())

    def test_policy_input_rejections(self):
        r = record([.9, .2, .8, .9])
        for n, rule in ((0, "all"), (5, "one"), (2, "other")):
            with self.assertRaises(ValueError):
                last.proposal(r, n, rule, (), None, False)
        r["candidates"][0] = 1
        with self.assertRaisesRegex(ValueError, "candidate set"):
            last.proposal(r, 4, "one", (), None, False)


if __name__ == "__main__":
    unittest.main()
