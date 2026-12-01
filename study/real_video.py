"""Replay the first 25 seconds of the 10 FPS OpenCV vtest sample as tracking CSV."""

import argparse
import csv
import sys

import cv2

from tracker import Tracker
from vision import MotionDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="path to the original vtest.avi")
    args = parser.parse_args()
    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        parser.error(f"could not open {args.video}")

    detector = MotionDetector()
    tracker = Tracker()
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(("frame", "id", "x", "y", "width", "height", "cx", "cy"))
    try:
        for frame_no in range(250):
            ok, frame = video.read()
            if not ok:
                parser.error(f"video stopped before frame {frame_no}")
            for track in tracker.update(detector.detect(frame)):
                output.writerow((frame_no, track.id, *track.box, *track.center))
    finally:
        video.release()


if __name__ == "__main__":
    main()
