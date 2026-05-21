"""Gesture recognition and system cursor control."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import pyautogui

from config import CursorConfig, GestureConfig, TrackingConfig
from hand_tracker import HandData
from utils import (
    Cooldown,
    CursorTrail,
    OneEuroLikeSmoother,
    Point,
    euclidean,
    get_screen_bounds,
    map_camera_to_screen,
    normalized_distance,
)


class Gesture(str, Enum):
    NONE = "Tracking"
    LEFT_CLICK = "Left Click"
    RIGHT_CLICK = "Right Click"
    DOUBLE_CLICK = "Double Click"
    DRAG = "Drag"
    SCROLL = "Scroll"
    PAUSED = "Paused"


@dataclass
class GestureState:
    gesture: Gesture = Gesture.NONE
    detail: str = "Ready"
    cursor: tuple[int, int] | None = None
    dragging: bool = False
    paused: bool = False


class GestureController:
    def __init__(
        self,
        cursor: CursorConfig,
        gesture: GestureConfig,
        tracking: TrackingConfig,
        trail_length: int = 18,
    ) -> None:
        self.cursor_config = cursor
        self.gesture_config = gesture
        self.tracking_config = tracking
        self.bounds = get_screen_bounds(cursor.multi_monitor)
        self.smoother = OneEuroLikeSmoother(
            alpha=cursor.smoothing,
            prediction=cursor.prediction,
            dead_zone_px=cursor.dead_zone_px,
            max_step_px=cursor.max_step_px,
            acceleration=cursor.acceleration,
        )
        self.cooldown = Cooldown(gesture.cooldown_seconds)
        self.trail = CursorTrail(maxlen=trail_length)
        self.state = GestureState()
        self._gesture_frames: dict[Gesture, int] = {gesture_name: 0 for gesture_name in Gesture}
        self._drag_started_at: float | None = None
        self._last_scroll_y: float | None = None
        self._last_recalibration = time.perf_counter()

    def update(self, hand: HandData | None, frame_width: int, frame_height: int) -> GestureState:
        if hand is None:
            self._release_drag()
            self.smoother.reset()
            self.state = GestureState(detail="Searching for hand")
            return self.state

        if self.tracking_config.auto_recalibration:
            self._maybe_recalibrate()

        gesture = self._recognize(hand)
        self._track_cursor(hand, frame_width, frame_height)

        if gesture == Gesture.PAUSED:
            self._release_drag()
            self.state.gesture = Gesture.PAUSED
            self.state.paused = True
            self.state.detail = "Open palm pause"
            return self.state

        self.state.paused = False
        self._handle_actions(gesture, hand)
        return self.state

    def shutdown(self) -> None:
        """Release any held mouse button before the application exits."""
        self._release_drag()

    def _track_cursor(self, hand: HandData, frame_width: int, frame_height: int) -> None:
        index_tip = hand.landmarks[8]
        target = map_camera_to_screen(
            index_tip,
            frame_width=frame_width,
            frame_height=frame_height,
            bounds=self.bounds,
            frame_reduction=self.tracking_config.frame_reduction,
            sensitivity=self.cursor_config.sensitivity,
        )
        smooth = self.smoother.update(target)
        x, y = int(smooth.x), int(smooth.y)
        pyautogui.moveTo(x, y, duration=0, tween=pyautogui.linear)
        self.trail.add((x, y))
        self.state.cursor = (x, y)

    def _handle_actions(self, gesture: Gesture, hand: HandData) -> None:
        self.state.gesture = gesture
        self.state.detail = "Cursor control active"

        if gesture == Gesture.LEFT_CLICK and self.cooldown.trigger("left"):
            pyautogui.click(button="left")
            self.state.detail = "Left click"
        elif gesture == Gesture.RIGHT_CLICK and self.cooldown.trigger("right"):
            pyautogui.click(button="right")
            self.state.detail = "Right click"
        elif gesture == Gesture.DOUBLE_CLICK and self.cooldown.trigger("double"):
            pyautogui.doubleClick()
            self.state.detail = "Double click"
        elif gesture == Gesture.DRAG:
            self._handle_drag()
        else:
            self._release_drag()

        if gesture == Gesture.SCROLL:
            self._handle_scroll(hand)

    def _handle_drag(self) -> None:
        now = time.perf_counter()
        if self._drag_started_at is None:
            self._drag_started_at = now
        if not self.state.dragging and now - self._drag_started_at >= self.gesture_config.drag_hold_seconds:
            pyautogui.mouseDown(button="left")
            self.state.dragging = True
        self.state.detail = "Drag mode"

    def _release_drag(self) -> None:
        self._drag_started_at = None
        if self.state.dragging:
            pyautogui.mouseUp(button="left")
        self.state.dragging = False
        self._last_scroll_y = None

    def _handle_scroll(self, hand: HandData) -> None:
        average_y = (hand.landmarks[8].y + hand.landmarks[12].y) / 2.0
        if self._last_scroll_y is None:
            self._last_scroll_y = average_y
            return
        dy = self._last_scroll_y - average_y
        self._last_scroll_y = average_y
        amount = int(dy * self.gesture_config.scroll_speed)
        if abs(amount) >= 1:
            pyautogui.scroll(amount)
            self.state.detail = f"Scroll {'up' if amount > 0 else 'down'}"

    def _recognize(self, hand: HandData) -> Gesture:
        landmarks = hand.landmarks
        palm = max(hand.palm_size, 1.0)
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]

        pinch = normalized_distance(thumb_tip, index_tip, palm)
        middle_pinch = normalized_distance(thumb_tip, middle_tip, palm)
        index_middle = normalized_distance(index_tip, middle_tip, palm)
        fingertips = [index_tip, middle_tip, ring_tip, pinky_tip]
        finger_cluster = sum(euclidean(point, landmarks[0]) for point in fingertips) / (4 * palm)

        extended = self._extended_fingers(hand)
        two_finger_scroll = extended["index"] and extended["middle"] and not extended["ring"] and not extended["pinky"]
        open_palm = sum(extended.values()) >= 4 and finger_cluster > self.gesture_config.open_palm_threshold
        fist = finger_cluster < self.gesture_config.fist_threshold

        candidate = Gesture.NONE
        if open_palm:
            candidate = Gesture.PAUSED
        elif fist:
            candidate = Gesture.DRAG
        elif two_finger_scroll and index_middle < self.gesture_config.scroll_activation_threshold * 2.3:
            candidate = Gesture.SCROLL
        elif pinch < self.gesture_config.double_click_threshold and extended["middle"]:
            candidate = Gesture.DOUBLE_CLICK
        elif pinch < self.gesture_config.pinch_threshold:
            candidate = Gesture.LEFT_CLICK
        elif middle_pinch < self.gesture_config.right_click_threshold:
            candidate = Gesture.RIGHT_CLICK

        return self._stable_gesture(candidate)

    def _stable_gesture(self, candidate: Gesture) -> Gesture:
        for gesture in self._gesture_frames:
            self._gesture_frames[gesture] = self._gesture_frames[gesture] + 1 if gesture == candidate else 0
        if self._gesture_frames[candidate] >= self.gesture_config.confidence_frames:
            return candidate
        return Gesture.NONE

    def _extended_fingers(self, hand: HandData) -> dict[str, bool]:
        lm = hand.landmarks
        return {
            "thumb": abs(lm[4].x - lm[2].x) > hand.palm_size * 0.28,
            "index": lm[8].y < lm[6].y,
            "middle": lm[12].y < lm[10].y,
            "ring": lm[16].y < lm[14].y,
            "pinky": lm[20].y < lm[18].y,
        }

    def _maybe_recalibrate(self) -> None:
        now = time.perf_counter()
        if now - self._last_recalibration > self.tracking_config.recalibration_interval_seconds:
            self.bounds = get_screen_bounds(self.cursor_config.multi_monitor)
            self._last_recalibration = now
