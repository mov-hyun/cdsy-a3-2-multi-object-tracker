"""Regenerate the standalone demo video with python -m study.demo."""

from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    source = cv2.imread(str(ROOT / "assets" / "target.png"))
    if source is None:
        raise FileNotFoundError("assets/target.png")
    label = cv2.resize(source, (180, 113), interpolation=cv2.INTER_AREA)
    width, height, fps = 960, 440, 12
    background = np.full((height, width, 3), (152, 161, 169), np.uint8)
    for y in range(36, height, 65):
        cv2.line(background, (0, y), (width - 1, y + 7), (138, 147, 154), 2)

    path = ROOT / "assets" / "demo.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"cannot open video writer for {path}")
    try:
        for frame_no in range(8 * fps):
            frame = background.copy()
            # First and last seconds show the empty background.
            if fps <= frame_no < 7 * fps:
                t = (frame_no - fps) / (6 * fps - 1)
                h, w = label.shape[:2]
                x = round(-w + t * (width + w))
                y = round(140 + 10 * np.sin(2 * np.pi * t))
                left, right = max(0, x), min(width, x + w)
                if right > left:
                    frame[y:y + h, left:right] = label[:, left - x:right - x]
                # The second object passes in front of the printed label.
                cx, cy = round(width + 37 - t * (width + 74)), 212
                cv2.circle(frame, (cx, cy), 36, (84, 81, 44), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 27, (168, 168, 108), 3, cv2.LINE_AA)
                cv2.line(frame, (cx - 13, cy - 8), (cx + 13, cy + 8),
                         (168, 168, 108), 4, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    print(f"{path.name}: {8 * fps} frames, {fps} fps, {width} x {height}")


if __name__ == "__main__":
    main()
