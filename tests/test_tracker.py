"""Regression checks for identity lifetime, assignment, and motion prediction."""

import itertools
import unittest

import numpy as np

from tracker import Tracker, hungarian_assignment


def box(x, y=0):
    return (x, y, 20, 20)


class TrackerTests(unittest.TestCase):
    def test_visibility_and_id_lifetime(self):
        for method in Tracker.METHODS:
            with self.subTest(method=method):
                tracker = Tracker(method=method, max_missed=1, trail_length=2)
                first = tracker.update([box(10)])[0]
                self.assertEqual(first.center, (20, 10))
                self.assertEqual(tracker.update([]), [])
                resumed = tracker.update([box(12)])[0]
                self.assertEqual(resumed.id, first.id)
                self.assertEqual(resumed.box, box(12))
                self.assertEqual(list(resumed.trail), [(20, 10), (22, 10)])
                moving = tracker.update([box(14)])[0]
                self.assertEqual(list(moving.trail), [(22, 10), (24, 10)])
                tracker.update([])
                tracker.update([])
                self.assertGreater(tracker.update([box(14)])[0].id, first.id)

    def test_hungarian_preserves_both_ids_when_greedy_exhausts_one_choice(self):
        for method, expected in [("greedy", {1, 3}), ("hungarian", {1, 2})]:
            tracker = Tracker(method=method, max_distance=6)
            tracker.update([box(0), box(8)])
            found = tracker.update([box(3), box(-5)])
            self.assertEqual({track.id for track in found}, expected)

    def test_iou_rejects_disjoint_boxes_even_if_their_centers_are_close(self):
        tracker = Tracker(method="iou")
        old_id = tracker.update([box(0)])[0].id
        new_id = tracker.update([box(20)])[0].id
        self.assertNotEqual(old_id, new_id)

    def test_velocity_extrapolation_through_a_gap_at_a_crossing(self):
        initial = [4, 68]
        outcomes = {}
        for method in ("greedy", "kalman"):
            tracker = Tracker(method=method)
            tracker.update([box(x) for x in initial])
            for t in (1, 2, 3):
                tracker.update([box(4 + t * 8), box(68 - t * 8)])
            tracker.update([])
            observed = tracker.update([box(28), box(44)])
            outcomes[method] = {track.box[0]: track.id for track in observed}
        self.assertEqual(outcomes["greedy"], {28: 1, 44: 2})
        self.assertEqual(outcomes["kalman"], {28: 2, 44: 1})


class AssignmentTests(unittest.TestCase):
    def test_hungarian_matches_exhaustive_rectangular_search(self):
        rng = np.random.default_rng(7)
        for shape in ((2, 4), (4, 2), (3, 3)):
            for _ in range(20):
                costs = rng.integers(-5, 15, size=shape).astype(float)
                costs[rng.random(shape) < 0.4] = np.inf
                rows, cols = shape
                possible = []
                for count in range(min(shape) + 1):
                    for chosen_rows in itertools.combinations(range(rows), count):
                        for chosen_cols in itertools.permutations(range(cols), count):
                            subtotal = sum(costs[r, c] for r, c in zip(chosen_rows, chosen_cols))
                            if np.isfinite(subtotal):
                                possible.append((-count, subtotal))
                assignment = hungarian_assignment(costs)
                self.assertEqual(len(set(r for r, _ in assignment)), len(assignment))
                self.assertEqual(len(set(c for _, c in assignment)), len(assignment))
                actual = (-len(assignment), sum(costs[r, c] for r, c in assignment))
                self.assertEqual(actual, min(possible))

    def test_empty_and_impossible_assignments(self):
        for costs in (np.empty((0, 4)), np.empty((3, 0)), np.full((2, 3), np.inf)):
            self.assertEqual(hungarian_assignment(costs), [])


if __name__ == "__main__":
    unittest.main()
