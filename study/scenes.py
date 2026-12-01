"""Render the four annotated 26-second control clips with python -m study.scenes."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 384, 216, 25
EVENT_COUNTS = {"single": 10, "cross": 10, "stop": 5, "light": 5}
FRAMES = 26 * FPS
SIDE = 34


@dataclass(frozen=True)
class Badge:
    name: str
    x: int
    y: int

    @property
    def box(self):
        return (self.x, self.y, SIDE, SIDE)


def scene(condition, frame):
    """0-indexed frame -> (1-indexed event, badges in paint order, light offset).

    Actors leave the scene completely between consecutive events. The labels and
    paths belong to the generator; the detector is only given the encoded pixels.
    """
    length = FRAMES // EVENT_COUNTS[condition]
    event, offset = divmod(frame, length)
    if offset < 15 or offset >= length - 5:
        return event + 1, [], 0
    t = offset - 15
    progress = t / (length - 21)
    lane = 71 + [0, 10, -9, 6, -4][event % 5]
    x = round(37 + progress * 270)
    reverse = event % 2 == 1
    light = 0
    if condition == "stop":
        if t < 22:
            x = 32 + t * 4
        elif t < 80 + event * 2:
            x = 116
        else:
            x = 116 + (t - 79 - event * 2) * 5
    if condition == "light":
        # Alternating on/off creates a rapid exposure change. Case 5 also
        # includes a ramp to separate slow adaptation from the sudden step.
        if 28 <= t < 73:
            light = [65, 85, 55, 95, 75][event]
        if event == 4 and t >= 73:
            light = max(0, 75 - (t - 73) * 3)
    if reverse:
        x = WIDTH - SIDE - x
    badges = [Badge("A", x, lane)]
    if condition == "cross":
        # Small vertical offsets vary the maximum area occluded by B.
        delta = [0, 5, 11, 15, 20, -2, -7, -13, -16, -19][event]
        badges.append(Badge("B", WIDTH - SIDE - x, lane + delta))
    return event + 1, badges, light


def render(background, badges, light):
    image = background.copy()
    for badge in badges:
        x, y = badge.x, badge.y
        color = (214, 150, 60) if badge.name == "A" else (59, 105, 221)
        cv2.rectangle(image, (x, y), (x+SIDE-1, y+SIDE-1), color, -1)
        cv2.rectangle(image, (x+1, y+1), (x+SIDE-2, y+SIDE-2), (242, 235, 207), 1)
        cv2.putText(image, badge.name, (x+6, y+25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (23, 23, 25), 2, cv2.LINE_AA)
    if light:
        image = cv2.convertScaleAbs(image, alpha=1, beta=light)
    return image


def main():
    y, x = np.indices((HEIGHT, WIDTH))
    luminance = (34 + ((x // 21 + y // 23) % 2) * 3 + x // 16).astype(np.uint8)
    bg = cv2.merge((luminance, luminance + 10, luminance + 5))
    directory = HERE / "videos"
    directory.mkdir(exist_ok=True)
    for condition in EVENT_COUNTS:
        path = directory / f"{condition}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create {path}")
        try:
            for index in range(FRAMES):
                _, badges, light = scene(condition, index)
                writer.write(render(bg, badges, light))
        finally:
            writer.release()
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
