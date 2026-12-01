"""Run the application detector/tracker on the encoded clips, then score separately."""
import argparse
import csv
from dataclasses import dataclass
from itertools import groupby, product
from pathlib import Path

import cv2
import numpy as np

from tracker import Tracker
from vision import MotionDetector
from study.scenes import EVENT_COUNTS, FRAMES, HERE, scene


RESULTS = HERE / "results"
DEFAULT = ("greedy", 0.01, 70)
OCCLUDED = -1
MISSING = 0


@dataclass(frozen=True)
class Observation:
    frame: int
    identity: int
    overlap: bool


def intersection(a, b):
    x = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return x * y


def annotate(badges, tracks):
    """One distinct detection per visible badge, sorted by count then total IoU.

    In an exact tie the front badge (B) is assigned first. Fully/mostly hidden
    A can never take a merged prediction from still-visible B.
    """
    identities = {}
    choices = []
    visible = []
    overlap = len(badges) == 2 and intersection(badges[0].box, badges[1].box) > 0
    for badge in reversed(badges):
        box = badge.box
        if badge.name == "A" and overlap:
            # B가 A 앞을 지나간다. A 면적의 절반 이상이 가려진 프레임은 A의 실패 집계에서 제외한다.
            fraction = intersection(box, badges[1].box) / (box[2] * box[3])
            if fraction >= 0.5:
                identities[badge.name] = OCCLUDED
                continue
        visible.append(badge)
        candidates = []
        for track in tracks:
            other = track.box
            area = intersection(box, other)
            iou = area / (box[2] * box[3] + other[2] * other[3] - area)
            if iou >= 0.25:
                candidates.append((track.id, iou))
        candidates.append((MISSING, 0))
        choices.append(candidates)

    # 박스 하나가 두 표식의 정답으로 중복 집계되지 않도록 한다. 대응 개수가 같으면 IoU 합이 큰 조합을 택한다.
    best_score = (-1, -1.)
    for option in product(*choices):
        used = [identity for identity, _ in option if identity != MISSING]
        if len(used) != len(set(used)):
            continue
        score = (len(used), sum(iou for _, iou in option))
        if score > best_score:
            best_score = score
            identities.update({badge.name: match[0] for badge, match in zip(visible, option)})
    return identities, overlap


def detail_tile(frame, tracks, badge, index):
    """Show actual tracker boxes relative to A; no evaluator state is overlaid."""
    crop = frame.copy()
    for track in tracks:
        x, y, w, h = track.box
        cv2.rectangle(crop, (x, y), (x+w-1, y+h-1), (30, 255, 30), 2)
    x, y, w, h = badge.box
    tile = crop[y-5:y+h+5, x-5:x+w+5].copy()
    tile = cv2.copyMakeBorder(tile, 0, 26, 0, 0, cv2.BORDER_CONSTANT)
    # 수동 판독자는 표식과 겹친 모든 검출 ID를 보고 실제로 어느 ID가 붙었는지 확인한다.
    nearby = [str(track.id) for track in tracks if intersection(track.box, badge.box)]
    cv2.putText(tile, ",".join(nearby) or "-", (2, tile.shape[0]-15),
                cv2.FONT_HERSHEY_SIMPLEX, .34, (70, 255, 70), 1, cv2.LINE_AA)
    cv2.putText(tile, str(index), (2, tile.shape[0]-3), cv2.FONT_HERSHEY_SIMPLEX,
                .36, (240, 240, 240), 1, cv2.LINE_AA)
    return tile


def save_tiles(tiles, path):
    width = 10
    tiles.extend([np.zeros_like(tiles[0])] * (-len(tiles) % width))
    rows = [np.hstack(tiles[i:i+width]) for i in range(0, len(tiles), width)]
    cv2.imwrite(str(path), np.vstack(rows))


def observe(condition, configurations, detail_dir):
    path = HERE / "videos" / f"{condition}.mp4"
    cap = cv2.VideoCapture(str(path))
    detectors = {lr: MotionDetector(learning_rate=lr) for _, lr, _ in configurations}
    trackers = {config: Tracker(method=config[0], max_distance=config[2]) for config in configurations}
    records = {config: [{} for _ in range(EVENT_COUNTS[condition])] for config in configurations}
    panels = [[] for _ in range(EVENT_COUNTS[condition])]
    tiles = []
    count = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            event, badges, _ = scene(condition, count)
            event_length = FRAMES // EVENT_COUNTS[condition]
            offset = count % event_length
            boxes = {lr: detector.detect(frame) for lr, detector in detectors.items()}
            for config, tracker in trackers.items():
                tracks = tracker.update(boxes[config[1]])
                ids, overlap = annotate(badges, tracks)
                for badge in badges:
                    observations = records[config][event - 1].setdefault(badge.name, [])
                    observations.append(Observation(count, ids[badge.name], overlap))
                positions = [21, 37, 53] if event_length == 65 else [24, 65, 107]
                if condition == "light":
                    positions = [39, 47, 56]
                if detail_dir and config == DEFAULT and badges:
                    tiles.append(np.vstack([detail_tile(frame, tracks, b, count) for b in badges]))
                if config == DEFAULT and offset in positions:
                    panels[event - 1].append(panel(frame, tracks, count, event))
            if offset == event_length - 1 and tiles:
                save_tiles(tiles, detail_dir / f"{condition}-{event:02}.png")
                tiles = []
            count += 1
    finally:
        cap.release()
    if count != FRAMES:
        raise RuntimeError(f"{path.name}: decoded {count} frames, expected {FRAMES}")
    cv2.imwrite(str(RESULTS / f"{condition}-review.jpg"),
                np.vstack([np.hstack(row) for row in panels]))
    return records


def panel(frame, tracks, index, event):
    # A·B 글자는 원본 영상에 그려진 표식이다. 그 위에 추적기의 박스와 ID를 그려 서로 대조한다.
    output = frame[42:161].copy()
    for track in tracks:
        x, y, w, h = track.box
        y -= 42
        cv2.rectangle(output, (x, y), (x+w-1, y+h-1), (95, 250, 101), 1)
        cv2.putText(output, f"#{track.id}", (x, max(y-2, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (90, 255, 90), 1, cv2.LINE_AA)
    cv2.putText(output, f"E{event:02d} F{index:03d}", (3, 111),
                cv2.FONT_HERSHEY_SIMPLEX, .44, (230, 230, 230), 1, cv2.LINE_AA)
    return output


def runs(observations):
    for identity, group in groupby(observations, key=lambda sample: sample.identity):
        block = list(group)
        yield identity, block[0].frame, block[-1].frame


def summarize(objects):
    failures = switches = retained = eligible = occluded = 0
    notes, interval_rows = [], []
    for name, observations in sorted(objects.items()):
        sequence = list(runs(observations))
        initial = next((identity for identity, _, _ in sequence if identity > 0), None)
        for identity, start, end in sequence:
            length = end - start + 1
            if identity == OCCLUDED:
                occluded += length
            else:
                eligible += length
                if identity == initial:
                    retained += length
                # 10프레임 연속 누락부터 해당 구간 전체를 실패 한 건으로 센다.
                if identity == MISSING and length >= 10:
                    failures += 1
                    notes.append(f"{name} 미검출 {start}~{end} ({length}f)")
            label = {MISSING: "미검출", OCCLUDED: "가림"}.get(identity, str(identity))
            interval_rows.append((name, start, end, label))
        crossing = [sample.frame for sample in observations if sample.overlap]
        if not crossing:
            continue
        # 교차 직전에 5프레임 이상 유지된 ID를 기준으로 삼고, 분리 후 다른 ID가 5프레임 이상 이어지면 교체 한 건으로 센다.
        before = [sample for sample in observations if sample.frame < crossing[0]]
        after = [sample for sample in observations if sample.frame > crossing[-1]]
        previous = next((i for i, a, b in reversed(list(runs(before))) if i > 0 and b-a+1 >= 5), None)
        for identity, start, end in runs(after):
            if identity <= 0 or end - start + 1 < 5:
                continue
            if previous is not None and previous != identity:
                switches += 1
                notes.append(f"{name} ID {previous}→{identity} ({start}~{end})")
            previous = identity
    return ((switches, failures, retained, eligible, occluded),
            " / ".join(notes) or "기준에 해당하는 ID 교체·추적 실패 없음", interval_rows)


def write_csv(filename, header, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail-dir", type=Path,
                        help="save frame-by-frame object crops with intersecting track IDs for visual review")
    detail_dir = parser.parse_args().detail_dir
    if detail_dir:
        detail_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    configs = [DEFAULT, ("hungarian", .01, 70), ("iou", .01, 70), ("kalman", .01, 70),
               ("greedy", .001, 70), ("greedy", .08, 70), ("greedy", .01, 25)]
    events, intervals, totals = [], [], []
    for condition, n_events in EVENT_COUNTS.items():
        for config, observations in observe(condition, configs, detail_dir).items():
            summary = np.zeros(7, dtype=int)
            for number, objects in enumerate(observations, start=1):
                counts, note, spans = summarize(objects)
                summary += (*counts, bool(counts[0]), bool(counts[1]))
                if config == DEFAULT:
                    for span in spans:
                        intervals.append((condition + ".mp4", number, *span))
                    start = (number - 1) * FRAMES // n_events
                    end = number * FRAMES // n_events - 1
                    events.append((condition + ".mp4", condition, number, start, end,
                                   counts[0], counts[1], counts[4], note))
            totals.append((*config, condition, n_events, *summary))
    write_csv("events.csv", ["영상명", "조건", "회차", "시작프레임", "끝프레임", "ID Switch 수",
                             "실패 수", "50% 이상 가림 객체프레임", "관찰 메모"], events)
    write_csv("intervals.csv", ["영상명", "회차", "실제 객체", "시작프레임", "끝프레임",
                                "관측 ID 또는 상태"], intervals)
    write_csv("comparison.csv", ["method", "learning_rate", "max_distance", "condition",
                                 "events", "id_switches", "failures", "initial_id_frames",
                                 "eligible_object_frames", "occluded_object_frames",
                                 "events_with_switch", "events_with_failure"], totals)


if __name__ == "__main__":
    main()
