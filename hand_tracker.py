"""MediaPipe based single-hand tracker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import TrackingConfig
from utils import Point


MODEL_FILE = Path(__file__).with_name("models") / "hand_landmarker.task"


@dataclass
class HandData:
    landmarks: list[Point]
    raw_landmarks: object
    handedness: str
    score: float
    bbox: tuple[int, int, int, int]
    palm_size: float


class HandTracker:
    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._use_tasks_api = not hasattr(mp, "solutions")
        if self._use_tasks_api:
            if not MODEL_FILE.exists():
                raise RuntimeError(f"Missing MediaPipe hand model: {MODEL_FILE}")
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(MODEL_FILE)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=config.max_num_hands,
                min_hand_detection_confidence=config.min_detection_confidence,
                min_hand_presence_confidence=config.min_tracking_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            self._hands = vision.HandLandmarker.create_from_options(options)
        else:
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=config.max_num_hands,
                model_complexity=config.model_complexity,
                min_detection_confidence=config.min_detection_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )

    def process(self, frame: np.ndarray) -> HandData | None:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        if self._use_tasks_api:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._hands.detect(image)
            return self._from_tasks_result(result, width, height)

        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None

        best_index = 0
        best_score = -1.0
        if result.multi_handedness:
            for index, hand_info in enumerate(result.multi_handedness):
                score = hand_info.classification[0].score
                if score > best_score:
                    best_index = index
                    best_score = score

        raw = result.multi_hand_landmarks[best_index]
        landmarks = [Point(lm.x * width, lm.y * height) for lm in raw.landmark]
        xs = [point.x for point in landmarks]
        ys = [point.y for point in landmarks]
        margin = 34
        x1 = max(int(min(xs)) - margin, 0)
        y1 = max(int(min(ys)) - margin, 0)
        x2 = min(int(max(xs)) + margin, width - 1)
        y2 = min(int(max(ys)) + margin, height - 1)
        palm_size = max(abs(landmarks[5].x - landmarks[17].x), abs(landmarks[0].y - landmarks[9].y), 1.0)

        handedness = "Unknown"
        score = best_score if best_score >= 0 else 1.0
        if result.multi_handedness:
            classification = result.multi_handedness[best_index].classification[0]
            handedness = classification.label
            score = classification.score

        return HandData(
            landmarks=landmarks,
            raw_landmarks=raw,
            handedness=handedness,
            score=score,
            bbox=(x1, y1, x2, y2),
            palm_size=palm_size,
        )

    def _from_tasks_result(self, result: object, width: int, height: int) -> HandData | None:
        if not result.hand_landmarks:
            return None

        best_index = 0
        best_score = -1.0
        for index, hand_info in enumerate(result.handedness or []):
            if hand_info and hand_info[0].score > best_score:
                best_index = index
                best_score = hand_info[0].score

        raw = result.hand_landmarks[best_index]
        landmarks = [Point(lm.x * width, lm.y * height) for lm in raw]
        xs = [point.x for point in landmarks]
        ys = [point.y for point in landmarks]
        margin = 34
        x1 = max(int(min(xs)) - margin, 0)
        y1 = max(int(min(ys)) - margin, 0)
        x2 = min(int(max(xs)) + margin, width - 1)
        y2 = min(int(max(ys)) + margin, height - 1)
        palm_size = max(abs(landmarks[5].x - landmarks[17].x), abs(landmarks[0].y - landmarks[9].y), 1.0)

        handedness = "Unknown"
        score = best_score if best_score >= 0 else 1.0
        if result.handedness:
            classification = result.handedness[best_index][0]
            handedness = classification.category_name
            score = classification.score

        return HandData(
            landmarks=landmarks,
            raw_landmarks=raw,
            handedness=handedness,
            score=score,
            bbox=(x1, y1, x2, y2),
            palm_size=palm_size,
        )

    def close(self) -> None:
        self._hands.close()
