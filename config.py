"""Configuration models and file loading for Gesture Link."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


APP_NAME = "Gesture Link - AI Motion Control"
CONFIG_FILE = Path(__file__).with_name("settings.json")


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    mirror: bool = True


@dataclass
class TrackingConfig:
    max_num_hands: int = 1
    model_complexity: int = 0
    min_detection_confidence: float = 0.68
    min_tracking_confidence: float = 0.62
    frame_reduction: int = 90
    auto_recalibration: bool = True
    recalibration_interval_seconds: float = 3.0


@dataclass
class CursorConfig:
    sensitivity: float = 1.15
    smoothing: float = 0.24
    prediction: float = 0.28
    dead_zone_px: float = 1.8
    acceleration: float = 0.18
    max_step_px: float = 170.0
    multi_monitor: bool = True


@dataclass
class GestureConfig:
    pinch_threshold: float = 0.045
    right_click_threshold: float = 0.052
    double_click_threshold: float = 0.041
    fist_threshold: float = 0.23
    open_palm_threshold: float = 0.55
    scroll_activation_threshold: float = 0.085
    scroll_speed: float = 5.0
    cooldown_seconds: float = 0.34
    drag_hold_seconds: float = 0.18
    confidence_frames: int = 3


@dataclass
class UiConfig:
    show_landmarks: bool = True
    show_cursor_trail: bool = True
    trail_length: int = 18
    hud_opacity: float = 0.38
    neon_color: tuple[int, int, int] = (255, 230, 40)
    accent_color: tuple[int, int, int] = (255, 150, 0)


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    cursor: CursorConfig = field(default_factory=CursorConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    @classmethod
    def load(cls, path: Path = CONFIG_FILE) -> "AppConfig":
        """Load settings from JSON, creating a default config on first run."""
        config = cls()
        if not path.exists():
            config.save(path)
            return config

        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return cls(
                camera=_merge_dataclass(CameraConfig, data.get("camera", {})),
                tracking=_merge_dataclass(TrackingConfig, data.get("tracking", {})),
                cursor=_merge_dataclass(CursorConfig, data.get("cursor", {})),
                gesture=_merge_dataclass(GestureConfig, data.get("gesture", {})),
                ui=_merge_dataclass(UiConfig, data.get("ui", {})),
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Unable to load config from {path}: {exc}") from exc

    def save(self, path: Path = CONFIG_FILE) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _merge_dataclass(model: type[Any], values: dict[str, Any]) -> Any:
    allowed = set(model.__dataclass_fields__.keys())
    filtered = {key: value for key, value in values.items() if key in allowed}
    return model(**filtered)
