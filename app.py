"""Run the Codyssey OpenCV multi-object tracker on a video or camera."""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tracker import Tracker
from vision import MotionDetector, TargetMatcher

ROOT = Path(__file__).resolve().parent
WINDOW = "Codyssey | Multi-object tracker"


class IntrusionZone:
    """Report the first observed center inside the rectangle and subsequent re-entries."""

    def __init__(self, rect=None):
        self.rect = rect
        self.start = None
        self.cursor = None
        self.last_inside = {}

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.cursor = (x, y)
        elif self.start is not None:
            self.cursor = (x, y)
            if event == cv2.EVENT_LBUTTONUP:
                x0, y0 = self.start
                if x != x0 and y != y0:
                    self.rect = (min(x, x0), min(y, y0), max(x, x0), max(y, y0))
                    self.last_inside.clear()
                self.start = self.cursor = None

    def observe(self, tracks, frame_index, max_missed):
        if self.rect is None:
            return [], []
        x0, y0, x1, y1 = self.rect
        inside = []
        entered = []
        # 잠깐 가려진 ID도 기억해야 같은 객체가 구역 안에서 다시 보일 때 진입이 중복 기록되지 않는다.
        self.last_inside = {key: seen for key, seen in self.last_inside.items()
                            if frame_index - seen <= max_missed + 1}
        for track in tracks:
            x, y = track.center
            if x0 <= x <= x1 and y0 <= y <= y1:
                inside.append(track.id)
                if track.id not in self.last_inside:
                    entered.append(track)
                self.last_inside[track.id] = frame_index
            else:
                self.last_inside.pop(track.id, None)
        return inside, entered

    def draw(self, frame):
        if self.rect:
            x0, y0, x1, y1 = self.rect
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 175, 255), 2)
        if self.start is not None:
            cv2.rectangle(frame, self.start, self.cursor, (255, 255, 255), 1)


def label(frame, text, origin, color=(240, 240, 240), scale=0.55):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x, y = origin
    cv2.rectangle(frame, (x - 2, y - height - 2), (x + width + 2, y + baseline),
                  (32, 34, 32), cv2.FILLED)
    cv2.putText(frame, text, origin, font, scale, color, 1, cv2.LINE_AA)


def annotate(frame, tracks, match, fps, frame_index, inside):
    for track in tracks:
        x, y, w, h = track.box
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (70, 225, 90), 2)
        cv2.polylines(frame, [np.int32(list(track.trail))], False, (60, 90, 255), 2)
        cv2.circle(frame, track.center, 3, (50, 230, 255), -1)
        label(frame, f"ID {track.id}", (x, max(14, y - 4)), (70, 255, 110))
    if match.found:
        cv2.polylines(frame, [np.int32(match.polygon)], True, (40, 45, 255), 2)
        label(frame, "TARGET DETECTED", (9, 42), (60, 95, 255), 0.68)
    fps_text = "--" if fps is None else f"{fps:.1f}"
    label(frame, f"FPS {fps_text}  |  frame {frame_index}", (9, 20))
    if inside:
        label(frame, "INTRUSION  ID " + ", ".join(map(str, inside)),
              (9, frame.shape[0] - 30), (30, 165, 255))
    label(frame, "q quit   s snapshot   p pause   drag: zone",
          (9, frame.shape[0] - 8), scale=0.43)


def run(args):
    source = args.camera if args.camera is not None else str(args.source)
    target = cv2.imread(str(args.target), cv2.IMREAD_COLOR)
    if target is None:
        raise ValueError(f"표적 이미지를 읽을 수 없습니다: {args.target}")
    matcher = TargetMatcher(target)
    detector = MotionDetector(learning_rate=args.learning_rate, min_area=args.min_area)
    tracker = Tracker(method=args.method, max_distance=args.max_distance,
                      max_missed=args.max_missed)
    zone = IntrusionZone(args.zone)
    cap = cv2.VideoCapture(source)
    writer = None
    event_file = None
    window_open = False
    processed = found_frames = entry_count = 0
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_path = args.artifacts / f"intrusions-{run_id}.csv"
    paused = False
    image = None
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (math.isfinite(source_fps) and 0 < source_fps <= 1000):
        source_fps = 30.0
    period = None
    last_frame_time = None
    try:
        if not cap.isOpened():
            raise ValueError(f"영상 입력을 열 수 없습니다: {source}")
        if args.output:
            if args.output.exists() or args.output.suffix.lower() != ".mp4":
                raise ValueError("--output에는 아직 존재하지 않는 .mp4 경로를 지정하세요")
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            window_open = True
            cv2.setMouseCallback(WINDOW, zone.mouse)
            # Wayland에서는 창이 닫혔는지 조회할 수 없어 종료 키로 판단한다.
            can_query_visibility = getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
        while True:
            tick = time.perf_counter()
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if processed == 0:
                        raise ValueError("디코딩한 첫 프레임이 없습니다")
                    if args.camera is not None:
                        raise ValueError("카메라 스트림이 중단되었습니다")
                    break
                # 움직이는 영역에는 추적 ID를 붙이고, 등록 표적은 정지해 있어도 찾을 수 있도록 프레임 전체에서 검색한다.
                tracks = tracker.update(detector.detect(frame))
                match = matcher.match(frame)
                inside, entries = zone.observe(tracks, processed, tracker.max_missed)
                if entries:
                    if event_file is None:
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        event_file = log_path.open("x", newline="", encoding="utf-8")
                        event_csv = csv.writer(event_file)
                        event_csv.writerow(["frame", "track_id", "center_x", "center_y",
                                            "zone_x0", "zone_y0", "zone_x1", "zone_y1"])
                    for track in entries:
                        event_csv.writerow([processed, track.id, *track.center, *zone.rect])
                    event_file.flush()
                    entry_count += len(entries)
                now = time.perf_counter()
                if last_frame_time is not None:
                    elapsed = max(now - last_frame_time, 1e-6)
                    period = elapsed if period is None else 0.9 * period + 0.1 * elapsed
                last_frame_time = now
                fps = 1 / period if period is not None else None
                annotate(frame, tracks, match, fps, processed, inside)
                image = frame
                if args.output:
                    if writer is None:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 source_fps, (frame.shape[1], frame.shape[0]))
                        if not writer.isOpened():
                            raise ValueError(f"MP4 출력을 열 수 없습니다: {args.output}")
                    recorded = image.copy()
                    zone.draw(recorded)
                    writer.write(recorded)
                processed += 1
                found_frames += int(match.found)
            if args.headless:
                continue
            display = image.copy()
            zone.draw(display)
            if paused:
                label(display, "PAUSED", (9, 66), (0, 230, 255))
            cv2.imshow(WINDOW, display)
            delay = 40 if paused else 1
            if not paused and args.camera is None:
                delay = max(1, round(1000 * (1 / source_fps - (time.perf_counter() - tick))))
            key = cv2.waitKey(delay) & 0xff
            if key in (ord("q"), 27):
                break
            if can_query_visibility and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("p"):
                paused = not paused
                if not paused:
                    # 멈춰 있던 시간이 재생 직후의 FPS를 떨어뜨리지 않도록 측정 기준을 다시 잡는다.
                    last_frame_time = period = None
            elif key == ord("s"):
                args.artifacts.mkdir(parents=True, exist_ok=True)
                snapshot = args.artifacts / f"snapshot-{run_id}-f{processed - 1}-{time.time_ns()}.png"
                if not cv2.imwrite(str(snapshot), display):
                    raise OSError(f"스냅샷 저장에 실패했습니다: {snapshot}")
                print(f"스냅샷 {snapshot}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if event_file is not None:
            event_file.close()
        if window_open:
            cv2.destroyAllWindows()
    print(f"처리 {processed}프레임 | 표적 검출 {found_frames}프레임 | 구역 진입 {entry_count}건")
    if event_file is not None:
        print(f"구역 진입 로그 {log_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="고전 컴퓨터 비전 기반 다중 객체 추적")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, default=ROOT / "assets/demo.mp4", help="입력 영상 파일")
    inputs.add_argument("--camera", type=int, help="웹캠 장치 번호 (예: 0)")
    parser.add_argument("--target", type=Path, default=ROOT / "assets/target.png", help="등록할 표적 이미지")
    parser.add_argument("--method", choices=Tracker.METHODS, default="greedy")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--min-area", type=int, default=200, help="최소 윤곽선 면적(px²)")
    parser.add_argument("--max-distance", type=float, default=70, help="최대 매칭 거리(px)")
    parser.add_argument("--max-missed", type=int, default=12, help="ID를 보존할 연속 미검출 프레임 수")
    parser.add_argument("--zone", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="영상 픽셀 좌표로 침입 구역 지정 (GUI에서는 마우스 드래그)")
    parser.add_argument("--output", type=Path, help="오버레이를 저장할 새 MP4 파일")
    parser.add_argument("--artifacts", type=Path, default=Path("output"), help="스냅샷과 진입 로그 폴더")
    parser.add_argument("--headless", action="store_true", help="GUI 없이 파일 전체 처리")
    args = parser.parse_args(argv)
    if args.zone and (args.zone[0] >= args.zone[2] or args.zone[1] >= args.zone[3]):
        parser.error("구역은 x0 < x1, y0 < y1이어야 합니다")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, OSError, cv2.error) as error:
        sys.exit(str(error))
