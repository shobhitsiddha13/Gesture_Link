"""Futuristic OpenCV HUD renderer for Gesture Link."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from config import UiConfig
from gesture_controller import GestureState
from hand_tracker import HandData
from utils import rounded_rectangle


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class UiOverlay:
    def __init__(self, config: UiConfig) -> None:
        self.config = config
        self._use_solutions_draw = hasattr(mp, "solutions")
        if self._use_solutions_draw:
            self._mp_draw = mp.solutions.drawing_utils
            self._mp_hands = mp.solutions.hands
            self._drawing_spec_landmark = self._mp_draw.DrawingSpec(color=(255, 230, 40), thickness=2, circle_radius=3)
            self._drawing_spec_connection = self._mp_draw.DrawingSpec(color=(255, 150, 0), thickness=2, circle_radius=2)

    def draw(self, frame: np.ndarray, hand: HandData | None, state: GestureState, fps: float, trail: list[tuple[int, int]]) -> np.ndarray:
        self._draw_background_grid(frame)
        if hand is not None:
            self._draw_hand(frame, hand)
        if self.config.show_cursor_trail:
            self._draw_trail(frame, trail)
        self._draw_hud(frame, state, fps, hand)
        self._draw_scanlines(frame)
        return frame

    def _draw_hand(self, frame: np.ndarray, hand: HandData) -> None:
        x1, y1, x2, y2 = hand.bbox
        for thickness, alpha in [(10, 0.10), (6, 0.18), (2, 1.0)]:
            overlay = frame.copy()
            rounded_rectangle(overlay, (x1, y1), (x2, y2), self.config.neon_color, thickness=thickness, radius=24)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        corner = 24
        color = self.config.accent_color
        cv2.line(frame, (x1, y1), (x1 + corner, y1), color, 2)
        cv2.line(frame, (x1, y1), (x1, y1 + corner), color, 2)
        cv2.line(frame, (x2, y1), (x2 - corner, y1), color, 2)
        cv2.line(frame, (x2, y1), (x2, y1 + corner), color, 2)
        cv2.line(frame, (x1, y2), (x1 + corner, y2), color, 2)
        cv2.line(frame, (x1, y2), (x1, y2 - corner), color, 2)
        cv2.line(frame, (x2, y2), (x2 - corner, y2), color, 2)
        cv2.line(frame, (x2, y2), (x2, y2 - corner), color, 2)

        if self.config.show_landmarks:
            if self._use_solutions_draw:
                self._mp_draw.draw_landmarks(
                    frame,
                    hand.raw_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._drawing_spec_landmark,
                    self._drawing_spec_connection,
                )
            else:
                self._draw_landmarks(frame, hand)

    def _draw_landmarks(self, frame: np.ndarray, hand: HandData) -> None:
        points = [(int(point.x), int(point.y)) for point in hand.landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], self.config.accent_color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 4, self.config.neon_color, -1, cv2.LINE_AA)
            cv2.circle(frame, point, 6, (30, 40, 45), 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, state: GestureState, fps: float, hand: HandData | None) -> None:
        height, width = frame.shape[:2]
        panel = frame.copy()
        cv2.rectangle(panel, (18, 18), (420, 142), (22, 28, 36), -1)
        rounded_rectangle(panel, (18, 18), (420, 142), self.config.neon_color, 2, 16)
        cv2.addWeighted(panel, self.config.hud_opacity, frame, 1 - self.config.hud_opacity, 0, frame)

        self._text(frame, "GESTURE LINK", (34, 50), 0.72, self.config.neon_color, 2)
        self._text(frame, "AI MOTION CONTROL", (35, 76), 0.42, (190, 210, 220), 1)
        self._text(frame, f"FPS {fps:05.1f}", (34, 112), 0.58, (220, 245, 255), 1)
        self._text(frame, f"MODE {state.gesture.value.upper()}", (178, 112), 0.58, self.config.accent_color, 1)

        status_color = (120, 255, 150) if hand else (90, 120, 150)
        status = state.detail.upper()
        self._pill(frame, (width - 380, 24), (width - 24, 72), status, status_color)

        if hand:
            self._text(frame, f"HAND {hand.handedness.upper()}  CONF {hand.score:.2f}", (width - 376, 106), 0.48, (205, 230, 240), 1)
        if state.dragging:
            self._text(frame, "DRAG LOCK", (width // 2 - 62, height - 38), 0.62, (80, 210, 255), 2)

    def _pill(self, frame: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, pt1, pt2, (18, 24, 32), -1)
        rounded_rectangle(overlay, pt1, pt2, color, 2, 18)
        cv2.addWeighted(overlay, 0.52, frame, 0.48, 0, frame)
        self._text(frame, text[:32], (pt1[0] + 16, pt1[1] + 31), 0.54, color, 1)

    def _draw_trail(self, frame: np.ndarray, trail: list[tuple[int, int]]) -> None:
        if len(trail) < 2:
            return
        height, width = frame.shape[:2]
        screen_x = [point[0] for point in trail]
        screen_y = [point[1] for point in trail]
        min_x, max_x = min(screen_x), max(screen_x)
        min_y, max_y = min(screen_y), max(screen_y)
        span_x = max(max_x - min_x, 1)
        span_y = max(max_y - min_y, 1)
        mapped = [
            (
                int(width - 180 + (x - min_x) / span_x * 130),
                int(height - 138 + (y - min_y) / span_y * 88),
            )
            for x, y in trail
        ]
        for index in range(1, len(mapped)):
            alpha = index / len(mapped)
            color = (int(255 * alpha), int(210 * alpha), 40)
            cv2.line(frame, mapped[index - 1], mapped[index], color, max(1, int(3 * alpha)))
        rounded_rectangle(frame, (width - 196, height - 152), (width - 28, height - 36), (95, 180, 210), 1, 12)

    def _draw_background_grid(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        overlay = frame.copy()
        step = 80
        for x in range(0, width, step):
            cv2.line(overlay, (x, 0), (x, height), (20, 48, 58), 1)
        for y in range(0, height, step):
            cv2.line(overlay, (0, y), (width, y), (20, 48, 58), 1)
        cv2.addWeighted(overlay, 0.16, frame, 0.84, 0, frame)

    def _draw_scanlines(self, frame: np.ndarray) -> None:
        frame[::4, :, :] = (frame[::4, :, :] * 0.92).astype(np.uint8)

    def _text(
        self,
        frame: np.ndarray,
        text: str,
        origin: tuple[int, int],
        scale: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
