"""Application entry point for Gesture Link."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from config import APP_NAME, AppConfig
from gesture_controller import GestureController
from hand_tracker import HandTracker
from ui_overlay import UiOverlay
from utils import FpsCounter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gesture Link - AI Motion Control")
    parser.add_argument("--camera", default=None, help="Webcam index to use, or 'auto'.")
    parser.add_argument("--sensitivity", type=float, default=None, help="Cursor sensitivity multiplier.")
    parser.add_argument("--smoothing", type=float, default=None, help="Smoothing alpha from 0.02 to 0.95.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview.")
    return parser


def apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.camera is not None and str(args.camera).lower() != "auto":
        config.camera.index = int(args.camera)
    if args.sensitivity is not None:
        config.cursor.sensitivity = args.sensitivity
    if args.smoothing is not None:
        config.cursor.smoothing = args.smoothing
    if args.no_mirror:
        config.camera.mirror = False
    return config


def configure_camera(capture: cv2.VideoCapture, config: AppConfig) -> None:
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
    capture.set(cv2.CAP_PROP_FPS, config.camera.fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera_index(index: int, config: AppConfig) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(index)
    if capture.isOpened():
        configure_camera(capture, config)
    return capture


def open_camera(config: AppConfig) -> cv2.VideoCapture:
    capture = open_camera_index(config.camera.index, config)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open webcam index {config.camera.index}.")
    return capture


def probe_camera(index: int, config: AppConfig, tracker: HandTracker, frames: int = 35) -> tuple[int, int]:
    capture = open_camera_index(index, config)
    if not capture.isOpened():
        return 0, 0

    reads = 0
    detections = 0
    try:
        for _ in range(frames):
            ok, frame = capture.read()
            if not ok:
                continue
            reads += 1
            if config.camera.mirror:
                frame = cv2.flip(frame, 1)
            if tracker.process(frame) is not None:
                detections += 1
    finally:
        capture.release()
    return reads, detections


def choose_camera(config: AppConfig, tracker: HandTracker, force_auto: bool) -> None:
    indexes = [config.camera.index, *[index for index in range(5) if index != config.camera.index]]
    best_index = config.camera.index
    best_reads = -1
    best_detections = -1

    for index in indexes:
        reads, detections = probe_camera(index, config, tracker)
        print(f"[Gesture Link] Camera {index}: {reads} frames, {detections} hand detections.")
        if detections > best_detections or (detections == best_detections and reads > best_reads):
            best_index = index
            best_reads = reads
            best_detections = detections

    if best_reads <= 0:
        raise RuntimeError("No readable webcam found.")
    if force_auto or best_detections > 0:
        config.camera.index = best_index
    print(f"[Gesture Link] Using camera index {config.camera.index}.")


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = apply_cli_overrides(AppConfig.load(), args)
        tracker = HandTracker(config.tracking)
        explicit_camera = args.camera is not None and str(args.camera).lower() != "auto"
        if not explicit_camera:
            choose_camera(config, tracker, force_auto=True)
        else:
            print(f"[Gesture Link] Using camera index {config.camera.index}.")
        capture = open_camera(config)
        controller = GestureController(config.cursor, config.gesture, config.tracking, config.ui.trail_length)
        overlay = UiOverlay(config.ui)
        fps_counter = FpsCounter()
    except Exception as exc:
        print(f"[Gesture Link] Startup failed: {exc}", file=sys.stderr)
        return 1

    cv2.namedWindow(APP_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(APP_NAME, 1180, 720)

    print("[Gesture Link] Running. Press Q or ESC to exit.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                time.sleep(0.02)
                continue

            if config.camera.mirror:
                frame = cv2.flip(frame, 1)

            hand = tracker.process(frame)
            height, width = frame.shape[:2]
            state = controller.update(hand, width, height)
            fps = fps_counter.tick()
            output = overlay.draw(frame, hand, state, fps, list(controller.trail.points))

            cv2.imshow(APP_NAME, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[Gesture Link] Runtime error: {exc}", file=sys.stderr)
        return 1
    finally:
        controller.shutdown()
        tracker.close()
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
