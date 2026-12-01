"""Classical OpenCV motion detection and planar target matching."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


class MotionDetector:
    """Keep one MOG2 background model per video stream."""

    def __init__(self, learning_rate: float = 0.01, min_area: float = 200):
        if not 0 <= learning_rate <= 1:
            raise ValueError("learning_rate must be between 0 and 1")
        if not np.isfinite(min_area) or min_area <= 0:
            raise ValueError("min_area must be positive")
        self.learning_rate = learning_rate
        self.min_area = min_area
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        mask = self.model.apply(frame, learningRate=self.learning_rate)
        # MOG2 마스크에서 그림자는 127, 전경은 255다. 전경만 남겨 그림자가 별도 객체로 잡히는 일을 줄인다.
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        # 열림으로 작은 점 잡음을 걷어내고, 닫힘으로 물체 내부의 작은 틈을 메워 윤곽을 구한다.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            # 배경 학습 초기나 조명이 급변할 때 화면 대부분이 하나의 물체로 잡히는 경우를 거른다.
            if width * height <= 0.85 * mask.size:
                boxes.append((x, y, width, height))
        return sorted(boxes)


@dataclass
class MatchResult:
    found: bool
    polygon: Optional[np.ndarray]
    scene_points: int
    ratio_matches: int
    inliers: int


def _grayscale(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("expected a non-empty uint8 image")
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class TargetMatcher:
    """Locate a textured, approximately planar target by matching ORB descriptors."""

    def __init__(self, image: np.ndarray):
        gray = _grayscale(image)
        self.orb = cv2.ORB_create(nfeatures=1000, edgeThreshold=15)
        self.reference_keypoints, self.descriptors = self._features(gray)
        self.reference_points = len(self.reference_keypoints)
        if self.reference_points < 8:
            raise ValueError("target needs at least 8 distinct ORB keypoints")
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        height, width = gray.shape
        self.corners = np.float32(
            [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
        )

    def _features(self, gray):
        if min(gray.shape) <= 2 * self.orb.getEdgeThreshold():
            return (), None
        return self.orb.detectAndCompute(gray, None)

    def match(self, frame: np.ndarray) -> MatchResult:
        gray = _grayscale(frame)
        points, descriptors = self._features(gray)
        result = MatchResult(False, None, len(points), 0, 0)
        if descriptors is None or len(points) < 2:
            return result

        # 가장 가까운 후보와 둘째 후보의 해밍 거리가 비슷하면 같은 무늬인지 구별하기 어렵다.
        # 거리 비율을 통과한 후보 중 같은 장면 특징점에 몰린 대응은 가장 가까운 하나만 쓴다.
        by_scene_index = {}
        for nearest, runner_up in self.bf.knnMatch(self.descriptors, descriptors, k=2):
            if nearest.distance >= 0.75 * runner_up.distance:
                continue
            existing = by_scene_index.get(nearest.trainIdx)
            if existing is None or nearest.distance < existing.distance:
                by_scene_index[nearest.trainIdx] = nearest
        matches = list(by_scene_index.values())
        result.ratio_matches = len(matches)
        if len(matches) < 8:
            return result

        src = np.float32([self.reference_keypoints[m.queryIdx].pt for m in matches])
        dst = np.float32([points[m.trainIdx].pt for m in matches])
        # 같은 평면 물체라면 대응점들이 하나의 원근 변환을 따라야 한다. RANSAC은 이 변환에 맞는 점 쌍을 찾는다.
        transform, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if transform is None or mask is None:
            return result
        result.inliers = int(mask.sum())
        if result.inliers < max(8, 0.5 * len(matches)):
            return result
        # 우연히 맞은 점들로 표적을 잘못 표시하지 않도록 등록 이미지의 네 모서리를 투영해 모양과 면적도 확인한다.
        polygon = cv2.perspectiveTransform(self.corners.reshape(-1, 1, 2), transform)
        if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
            return result
        area = cv2.contourArea(polygon)
        if not 64 <= area <= 4 * gray.size:
            return result
        result.found = True
        result.polygon = polygon.reshape(4, 2)
        return result
