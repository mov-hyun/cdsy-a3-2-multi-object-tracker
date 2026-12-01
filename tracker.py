"""Match motion detections across video frames and retain short track histories."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def hungarian_assignment(costs):
    """Return a maximum-cardinality, minimum-cost matching; inf forbids an edge.

    Implemented with row/column potentials and successive augmenting paths.
    Rectangular inputs require O(min(rows, cols)**2 * max(rows, cols)) work.
    """
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 2:
        raise ValueError("costs must be a matrix")
    if np.isnan(costs).any() or np.isneginf(costs).any():
        raise ValueError("costs must be finite or positive infinity")
    transposed = costs.shape[0] > costs.shape[1]
    if transposed:
        costs = costs.T
    rows, cols = costs.shape
    allowed = np.isfinite(costs)
    if not allowed.any():
        return []

    # 허용된 쌍의 비용을 0~1로 맞추면 그 합은 최대 rows다. 금지된 쌍에 rows+1을
    # 부과해 유효한 쌍을 최대한 많이 연결하고, 개수가 같으면 총비용이 작은 조합을 고른다.
    values = costs[allowed]
    scale = max(1.0, abs(values.min()), abs(values.max()))
    scaled = values / scale
    weights = np.full(costs.shape, rows + 1.0)
    span = scaled.max() - scaled.min()
    weights[allowed] = (scaled - scaled.min()) / span if span else 0.0

    row_potential = np.zeros(rows + 1)
    col_potential = np.zeros(cols + 1)
    owner = np.zeros(cols + 1, dtype=int)
    for row in range(1, rows + 1):
        # 0번 열은 아직 짝이 없는 행의 탐색 출발점이다.
        owner[0] = row
        col = 0
        visited = np.zeros(cols + 1, dtype=bool)
        slack = np.full(cols + 1, np.inf)
        previous = np.zeros(cols + 1, dtype=int)
        while owner[col] != 0:
            visited[col] = True
            active_row = owner[col]
            candidates = np.flatnonzero(~visited)
            reduced = weights[active_row - 1, candidates - 1]
            reduced = reduced - row_potential[active_row] - col_potential[candidates]
            better = reduced < slack[candidates]
            slack[candidates[better]] = reduced[better]
            previous[candidates[better]] = col
            col = candidates[np.argmin(slack[candidates])]
            step = slack[col]
            row_potential[owner[visited]] += step
            col_potential[visited] -= step
            slack[candidates] -= step

        # 빈 열을 찾으면 경로를 거슬러 기존 짝을 재배치하고 새 행까지 연결한다.
        while col:
            parent = previous[col]
            owner[col] = owner[parent]
            col = parent

    pairs = []
    for col, row in enumerate(owner[1:]):
        if row and allowed[row - 1, col]:
            pair = (col, int(row - 1)) if transposed else (int(row - 1), col)
            pairs.append(pair)
    return sorted(pairs)


def _greedy_assignment(costs):
    # 비용이 낮은 쌍부터 확정한다. 이미 쓰인 ID나 검출 박스는 다른 쌍에 배정할 수 없다.
    rows, cols = np.nonzero(np.isfinite(costs))
    order = np.argsort(costs[rows, cols], kind="stable")
    used_rows, used_cols = set(), set()
    pairs = []
    for index in order:
        row, col = rows[index], cols[index]
        if row not in used_rows and col not in used_cols:
            pairs.append((row, col))
            used_rows.add(row)
            used_cols.add(col)
    return pairs


def _iou_matrix(previous, current):
    left = np.asarray(previous, dtype=float)[:, None, :]
    right = np.asarray(current, dtype=float)[None, :, :]
    start = np.maximum(left[..., :2], right[..., :2])
    end = np.minimum(left[..., :2] + left[..., 2:], right[..., :2] + right[..., 2:])
    intersection = np.prod(np.maximum(0, end - start), axis=2)
    union = np.prod(left[..., 2:], axis=2) + np.prod(right[..., 2:], axis=2) - intersection
    return intersection / union


def _motion_filter(center):
    # 한 프레임 동안 속도가 일정하다고 가정한다. 관측한 중심 (x, y)로 속도까지 추정한다.
    motion = cv2.KalmanFilter(4, 2)
    motion.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    motion.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    motion.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
    motion.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
    motion.errorCovPost = np.diag([4, 4, 100, 100]).astype(np.float32)
    motion.statePost = np.array([center[0], center[1], 0, 0], np.float32).reshape(4, 1)
    return motion


@dataclass
class Track:
    id: int
    box: tuple
    center: tuple
    trail: deque
    missed: int = 0
    _motion: object = field(default=None, repr=False)


class Tracker:
    """Update once per frame with (x, y, width, height) boxes.

    All modes return currently observed tracks sorted by ID. Unobserved tracks
    can be matched again for up to max_missed consecutive empty observations.
    """

    METHODS = ("greedy", "hungarian", "iou", "kalman")

    def __init__(self, method="greedy", max_distance=70, max_missed=12,
                 min_iou=0.15, trail_length=64):
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        if not np.isfinite(max_distance) or max_distance < 0 or max_missed < 0:
            raise ValueError("max_distance and max_missed must be nonnegative")
        if not 0 < min_iou <= 1 or trail_length < 1:
            raise ValueError("min_iou must be in (0, 1] and trail_length must be positive")
        self.method = method
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.min_iou = min_iou
        self.trail_length = trail_length
        self._tracks = {}
        self._next_id = 1

    def update(self, boxes):
        boxes = [tuple(map(int, box)) for box in boxes]
        if any(len(box) != 4 or min(box[2:]) <= 0 for box in boxes):
            raise ValueError("each box needs (x, y, positive width, positive height)")
        centers = [(x + w // 2, y + h // 2) for x, y, w, h in boxes]
        previous = list(self._tracks.values())
        if self.method == "kalman":
            # 가려진 동안에도 위치를 예측해야 다시 나타난 물체를 예상 이동 경로에서 찾을 수 있다.
            positions = [track._motion.predict()[:2, 0] for track in previous]
        else:
            positions = [track.center for track in previous]
        pairs = []
        if previous and boxes:
            if self.method == "iou":
                overlap = _iou_matrix([track.box for track in previous], boxes)
                # 두 박스가 많이 겹칠수록 1 - IoU가 작아진다. 겹침이 부족한 쌍은 후보에서 뺀다.
                costs = np.where(overlap >= self.min_iou, 1 - overlap, np.inf)
            else:
                # 각 ID의 기준 위치와 현재 박스 중심 사이의 거리를 구하고, 너무 먼 쌍은 연결 후보에서 뺀다.
                delta = np.asarray(positions)[:, None, :] - np.asarray(centers)[None, :, :]
                distances = np.linalg.norm(delta, axis=2)
                costs = np.where(distances <= self.max_distance, distances, np.inf)
            assign = hungarian_assignment if self.method == "hungarian" else _greedy_assignment
            pairs = assign(costs)

        observed_rows = set()
        observed_cols = set()
        for row, col in pairs:
            track = previous[row]
            track.box = boxes[col]
            track.center = centers[col]
            track.trail.append(track.center)
            track.missed = 0
            if track._motion is not None:
                track._motion.correct(np.array(track.center, np.float32).reshape(2, 1))
            observed_rows.add(row)
            observed_cols.add(col)

        # 잠시 보이지 않는 ID는 재등장에 대비해 보존한다. 기본값에서는 13번째 연속 미검출 때 만료된다.
        for row, track in enumerate(previous):
            if row not in observed_rows:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self._tracks[track.id]
        for col, box in enumerate(boxes):
            if col not in observed_cols:
                center = centers[col]
                trail = deque([center], maxlen=self.trail_length)
                track = Track(self._next_id, box, center, trail)
                if self.method == "kalman":
                    track._motion = _motion_filter(center)
                self._tracks[track.id] = track
                self._next_id += 1
        return [track for track in self._tracks.values() if track.missed == 0]
