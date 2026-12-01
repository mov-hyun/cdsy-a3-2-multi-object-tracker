import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2

import app


class AppTest(unittest.TestCase):
    def test_mouse_zone_logs_entries_only(self):
        zone = app.IntrusionZone()
        zone.mouse(cv2.EVENT_LBUTTONDOWN, 100, 100, 0, None)
        zone.mouse(cv2.EVENT_LBUTTONUP, 50, 40, 0, None)
        self.assertEqual(zone.rect, (50, 40, 100, 100))
        t = SimpleNamespace(id=4, center=(50, 40))
        self.assertEqual(zone.observe([t], 1, 12), ([4], [t]))
        self.assertEqual(zone.observe([], 2, 12), ([], []))
        self.assertEqual(zone.observe([t], 3, 12), ([4], []))
        t.center = (101, 100)
        self.assertEqual(zone.observe([t], 4, 12), ([], []))
        t.center = (100, 100)
        self.assertEqual(zone.observe([t], 5, 12), ([4], [t]))

    def test_pause_snapshot_resume_and_quit(self):
        # Only replace the desktop boundary. Capture, pipeline, writer and PNG are real.
        source = str(app.ROOT / "study/videos/single.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            args = app.parse_args(["--source", source, "--artifacts", tmp,
                                   "--output", str(directory / "overlay.mp4"),
                                   "--zone", "0", "0", "383", "215"])
            keys = [-1] * 19 + [ord("p"), ord("s"), ord("s"), ord("p"), ord("q")]
            with patch.multiple(cv2, namedWindow=lambda *a: None, setMouseCallback=lambda *a: None,
                                imshow=lambda *a: None, destroyAllWindows=lambda: None,
                                getWindowProperty=lambda *a: 1), \
                    patch.object(cv2, "waitKey", side_effect=keys), redirect_stdout(StringIO()):
                app.run(args)
            snapshots = sorted(directory.glob("snapshot-*-f19-*.png"))
            self.assertEqual(len(snapshots), 2)
            self.assertEqual(snapshots[0].read_bytes(), snapshots[1].read_bytes())
            with next(directory.glob("intrusions-*.csv")).open() as stream:
                entries = list(csv.DictReader(stream))
            self.assertEqual([(e["frame"], e["track_id"]) for e in entries], [("15", "1")])
            cap = cv2.VideoCapture(str(directory / "overlay.mp4"))
            try:
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 21)
                self.assertTrue(cap.read()[0])
            finally:
                cap.release()


if __name__ == "__main__":
    unittest.main()
