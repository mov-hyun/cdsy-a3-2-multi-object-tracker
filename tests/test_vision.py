import unittest

import numpy as np

from study.features import make_target, scene
from vision import MotionDetector, TargetMatcher


class MotionTests(unittest.TestCase):
    def test_small_noise_and_global_changes_do_not_become_objects(self):
        detector = MotionDetector()
        background = np.zeros((100, 160, 3), np.uint8)
        for _ in range(12):
            self.assertEqual(detector.detect(background), [])
        frame = background.copy()
        frame[10:13, 10:13] = 255
        frame[35:60, 65:90] = 255
        self.assertEqual(detector.detect(frame), [(65, 35, 25, 25)])
        self.assertEqual(detector.detect(np.full_like(frame, 255)), [])


class MatchingTests(unittest.TestCase):
    def test_covered_label_retains_correct_location(self):
        target = make_target()
        frame, truth = scene(target, "cover50", 0, 0.5)
        result = TargetMatcher(target).match(frame)
        self.assertTrue(result.found)
        self.assertLess(np.linalg.norm(result.polygon - truth, axis=1).mean(), 5)
        self.assertLessEqual(result.inliers, result.ratio_matches)

    def test_untargeted_frames_do_not_report_match(self):
        target = make_target()
        matcher = TargetMatcher(target)
        background, _ = scene(target, "absent", 0, 0)
        for frame in (background, np.zeros((1, 1), np.uint8)):
            result = matcher.match(frame)
            self.assertFalse(result.found)
            self.assertIsNone(result.polygon)

    def test_featureless_registration_reports_the_problem(self):
        with self.assertRaisesRegex(ValueError, "keypoints"):
            TargetMatcher(np.zeros((1, 1), np.uint8))


if __name__ == "__main__":
    unittest.main()
