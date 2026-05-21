"""Shared utilities for smoothing, geometry, timing, and monitor detection."""

from __future__ import annotations

import ctypes
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable

import cv2
import numpy as np
import pyautogui


pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def as_int(self) -> tuple[int, int]:
        return int(self.x), int(self.y)


@dataclass(frozen=True)
class ScreenBounds:
    left: int
    top: int
    width: int
    height: int


class FpsCounter:
    def __init__(self, sample_size: int = 24) -> None:
        self._times: Deque[float] = deque(maxlen=sample_size)
        self._last = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        delta = max(now - self._last, 1e-6)
        self._last = now
        self._times.append(1.0 / delta)
        return sum(self._times) / len(self._times)


class Cooldown:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._last: dict[str, float] = {}

    def ready(self, key: str) -> bool:
        return time.perf_counter() - self._last.get(key, 0.0) >= self.seconds

    def trigger(self, key: str) -> bool:
        if not self.ready(key):
            return False
        self._last[key] = time.perf_counter()
        return True


class OneEuroLikeSmoother:
    """Fast adaptive smoother tuned for cursor control."""

    def __init__(
        self,
        alpha: float,
        prediction: float,
        dead_zone_px: float,
        max_step_px: float,
        acceleration: float,
    ) -> None:
        self.alpha = clamp(alpha, 0.02, 0.95)
        self.prediction = prediction
        self.dead_zone_px = dead_zone_px
        self.max_step_px = max_step_px
        self.acceleration = acceleration
        self.position: Point | None = None
        self.velocity = Point(0.0, 0.0)
        self._last_time = time.perf_counter()

    def reset(self) -> None:
        self.position = None
        self.velocity = Point(0.0, 0.0)
        self._last_time = time.perf_counter()

    def update(self, target: Point) -> Point:
        now = time.perf_counter()
        dt = max(now - self._last_time, 1.0 / 120.0)
        self._last_time = now

        if self.position is None:
            self.position = target
            return target

        dx = target.x - self.position.x
        dy = target.y - self.position.y
        distance = math.hypot(dx, dy)
        if distance < self.dead_zone_px:
            return self.position

        speed_boost = clamp(distance / 180.0, 0.0, 1.0) * self.acceleration
        adaptive_alpha = clamp(self.alpha + speed_boost, 0.02, 0.92)

        step = min(distance, self.max_step_px)
        scale = step / distance if distance > 0 else 1.0
        next_x = self.position.x + dx * scale * adaptive_alpha
        next_y = self.position.y + dy * scale * adaptive_alpha

        vx = (next_x - self.position.x) / dt
        vy = (next_y - self.position.y) / dt
        self.velocity = Point(vx, vy)

        predicted = Point(
            next_x + vx * dt * self.prediction,
            next_y + vy * dt * self.prediction,
        )
        self.position = predicted
        return predicted


class CursorTrail:
    def __init__(self, maxlen: int) -> None:
        self.points: Deque[tuple[int, int]] = deque(maxlen=maxlen)

    def add(self, point: tuple[int, int]) -> None:
        self.points.append(point)

    def clear(self) -> None:
        self.points.clear()


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def euclidean(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def normalized_distance(a: Point, b: Point, scale: float) -> float:
    return euclidean(a, b) / max(scale, 1e-6)


def landmark_point(landmarks: Iterable, index: int, width: int, height: int) -> Point:
    landmark = list(landmarks)[index]
    return Point(landmark.x * width, landmark.y * height)


def get_screen_bounds(use_multi_monitor: bool) -> ScreenBounds:
    if use_multi_monitor:
        try:
            user32 = ctypes.windll.user32
            left = user32.GetSystemMetrics(76)
            top = user32.GetSystemMetrics(77)
            width = user32.GetSystemMetrics(78)
            height = user32.GetSystemMetrics(79)
            if width > 0 and height > 0:
                return ScreenBounds(left, top, width, height)
        except Exception:
            pass
    width, height = pyautogui.size()
    return ScreenBounds(0, 0, int(width), int(height))


def map_camera_to_screen(
    point: Point,
    frame_width: int,
    frame_height: int,
    bounds: ScreenBounds,
    frame_reduction: int,
    sensitivity: float,
) -> Point:
    usable_width = max(frame_width - frame_reduction * 2, 1)
    usable_height = max(frame_height - frame_reduction * 2, 1)
    norm_x = clamp((point.x - frame_reduction) / usable_width, 0.0, 1.0)
    norm_y = clamp((point.y - frame_reduction) / usable_height, 0.0, 1.0)
    norm_x = 0.5 + (norm_x - 0.5) * sensitivity
    norm_y = 0.5 + (norm_y - 0.5) * sensitivity
    return Point(
        bounds.left + clamp(norm_x, 0.0, 1.0) * bounds.width,
        bounds.top + clamp(norm_y, 0.0, 1.0) * bounds.height,
    )


def rounded_rectangle(
    image: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    radius: int = 18,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    radius = min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2)
    cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
