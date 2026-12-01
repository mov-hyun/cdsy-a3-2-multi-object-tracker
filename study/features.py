"""Reproduce the controlled ORB experiment with python -m study.features."""

import csv
from pathlib import Path

import cv2
import numpy as np

from vision import TargetMatcher


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets" / "target.png"
RESULTS = ROOT / "study" / "results"
CASES = [
    ("front", 0, 0),
    ("rotate30", 30, 0),
    ("rotate60", 60, 0),
    ("cover30", 0, 0.30),
    ("cover50", 0, 0.50),
    ("dim", 0, 0),
    ("glare", 0, 0),
    ("absent", 0, 0),
]


def make_target():
    """Draw an original asymmetric parcel label for printing or screen display."""
    label = np.full((204, 324, 3), (224, 242, 248), np.uint8)
    ink = (42, 43, 38)
    accent = (74, 80, 171)
    cv2.rectangle(label, (3, 3), (320, 200), ink, 4)
    cv2.rectangle(label, (14, 15), (76, 75), accent, -1)
    plane = np.int32([(20, 45), (70, 22), (53, 66), (44, 49), (32, 57)])
    cv2.fillPoly(label, [plane], (248, 246, 231), cv2.LINE_AA)
    cv2.line(label, (44, 49), (66, 26), accent, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(label, "PARCEL", (86, 46), font, 1.12, ink, 3, cv2.LINE_AA)
    cv2.putText(label, "FIELD SAMPLE 017", (87, 68), font, 0.47, ink, 1, cv2.LINE_AA)
    cv2.line(label, (14, 85), (310, 85), ink, 2)
    cv2.putText(label, "A3 / 02", (12, 139), font, 1.58, ink, 3, cv2.LINE_AA)
    cv2.circle(label, (266, 117), 23, accent, 3, cv2.LINE_AA)
    cv2.putText(label, "Q7", (249, 123), font, 0.62, ink, 2, cv2.LINE_AA)
    barcode = "101100101000111010011010110001001101001110100101"
    for i, bit in enumerate(barcode):
        if bit == "1":
            cv2.rectangle(label, (16 + 4 * i, 156), (19 + 4 * i, 186), ink, -1)
    cv2.putText(label, "TRACK", (225, 178), font, 0.67, ink, 2, cv2.LINE_AA)
    return label


def scene(target, name, angle, cover):
    height, width = 450, 600
    frame = np.full((height, width, 3), (140, 151, 158), np.uint8)
    for row in range(0, height, 71):
        cv2.line(frame, (0, row), (width, row + 18), (117, 125, 131), 2)
    # Unrelated edges and text compete for descriptors in every condition.
    cv2.circle(frame, (40, 52), 21, (88, 93, 96), 4, cv2.LINE_AA)
    cv2.putText(frame, "DESK 42", (425, 419), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (59, 62, 65), 2, cv2.LINE_AA)
    if name == "absent":
        return frame, None

    h, w = target.shape[:2]
    pose = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    pose[:, 2] += [(width - w) / 2, (height - h) / 2]
    frame = cv2.warpAffine(target, pose, (width, height), dst=frame,
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    corners = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    polygon = cv2.transform(corners[None], pose)[0]
    if cover:
        # All covers are front views. Keep exactly round(w * cover) covered columns.
        x, y = np.rint(polygon[0]).astype(int)
        frame[y:y+h, x:x+round(w * cover)] = (110, 111, 111)
    if name == "dim":
        frame = cv2.convertScaleAbs(frame, alpha=0.35)
    if name == "glare":
        # A local saturation gradient washes out edges on the label.
        rows, cols = np.ogrid[:height, :width]
        strength = np.exp(-((cols - 255) ** 2 / 125 ** 2 +
                            (rows - 225) ** 2 / 100 ** 2))
        frame = np.clip(frame + 350 * strength[:, :, None], 0, 255).astype(np.uint8)
    return frame, polygon


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    target = make_target()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(TARGET), target):
        raise OSError(f"cannot write {TARGET}")
    matcher = TargetMatcher(cv2.imread(str(TARGET)))
    rows, panels = [], []
    for name, angle, cover in CASES:
        frame, truth = scene(target, name, angle, cover)
        match = matcher.match(frame)
        corner_error = ""
        if match.found and truth is not None:
            errors = np.linalg.norm(match.polygon - truth, axis=1)
            corner_error = round(float(np.mean(errors)), 2)
        rows.append({
            "condition": name, "reference_points": matcher.reference_points,
            "scene_points": match.scene_points, "ratio_matches": match.ratio_matches,
            "inliers": match.inliers,
            "match_rate_pct": round(100 * match.inliers / matcher.reference_points, 2),
            "found": int(match.found), "mean_corner_error_px": corner_error,
        })
        if match.found:
            cv2.polylines(frame, [np.rint(match.polygon).astype(np.int32)],
                          True, (55, 165, 50), 3, cv2.LINE_AA)
        panel = cv2.resize(frame, (360, 270), interpolation=cv2.INTER_AREA)
        bar = np.full((30, 360, 3), 36, np.uint8)
        label = f"{name}   |   {match.inliers} inliers"
        cv2.putText(bar, label, (9, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.51, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(np.vstack((panel, bar)))
    with (RESULTS / "feature-matches.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sheet = np.vstack([np.hstack(panels[i:i + 2]) for i in range(0, len(panels), 2)])
    if not cv2.imwrite(str(RESULTS / "feature-matches.jpg"), sheet):
        raise OSError("cannot write feature comparison sheet")
    print(f"OpenCV {cv2.__version__}; NumPy {np.__version__}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
