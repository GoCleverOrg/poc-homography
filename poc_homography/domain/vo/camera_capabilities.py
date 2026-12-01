"""Camera capabilities value object (degrees-based, real hardware ranges)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from poc_homography.types import Degrees, FocusSteps, Unitless


def _opt_steps(value: Any) -> FocusSteps | None:
    return FocusSteps(int(value)) if value is not None else None


def _opt_float(value: Any) -> float | None:
    return float(value) if value is not None else None


@dataclass(frozen=True)
class CameraCapabilities:
    """PTZ camera position and speed limits, expressed in degrees.

    Built from the mira-camera SDK PTZ limits: pan/tilt in degrees and zoom as a
    magnification. Focus and speed bounds are ``None`` when the SDK does not
    report them.

    Attributes:
        pan_min: Minimum pan (azimuth) in degrees.
        pan_max: Maximum pan (azimuth) in degrees.
        tilt_min: Minimum tilt (elevation) in degrees.
        tilt_max: Maximum tilt (elevation) in degrees.
        zoom_min: Minimum zoom factor (dimensionless).
        zoom_max: Maximum zoom factor (dimensionless).
        focus_min: Minimum focus position in raw lens steps.
        focus_max: Maximum focus position in raw lens steps.
        pan_speed_min: Minimum horizontal pan speed (degrees/second).
        pan_speed_max: Maximum horizontal pan speed (degrees/second).
        tilt_speed_min: Minimum vertical tilt speed (degrees/second).
        tilt_speed_max: Maximum vertical tilt speed (degrees/second).
    """

    pan_min: Degrees
    pan_max: Degrees
    tilt_min: Degrees
    tilt_max: Degrees
    zoom_min: Unitless
    zoom_max: Unitless
    focus_min: FocusSteps | None = None
    focus_max: FocusSteps | None = None
    pan_speed_min: float | None = None
    pan_speed_max: float | None = None
    tilt_speed_min: float | None = None
    tilt_speed_max: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "pan_min": float(self.pan_min),
            "pan_max": float(self.pan_max),
            "tilt_min": float(self.tilt_min),
            "tilt_max": float(self.tilt_max),
            "zoom_min": float(self.zoom_min),
            "zoom_max": float(self.zoom_max),
            "focus_min": int(self.focus_min) if self.focus_min is not None else None,
            "focus_max": int(self.focus_max) if self.focus_max is not None else None,
            "pan_speed_min": self.pan_speed_min,
            "pan_speed_max": self.pan_speed_max,
            "tilt_speed_min": self.tilt_speed_min,
            "tilt_speed_max": self.tilt_speed_max,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraCapabilities:
        """Create :class:`CameraCapabilities` from a dictionary."""
        return cls(
            pan_min=Degrees(float(data["pan_min"])),
            pan_max=Degrees(float(data["pan_max"])),
            tilt_min=Degrees(float(data["tilt_min"])),
            tilt_max=Degrees(float(data["tilt_max"])),
            zoom_min=Unitless(float(data["zoom_min"])),
            zoom_max=Unitless(float(data["zoom_max"])),
            focus_min=_opt_steps(data.get("focus_min")),
            focus_max=_opt_steps(data.get("focus_max")),
            pan_speed_min=_opt_float(data.get("pan_speed_min")),
            pan_speed_max=_opt_float(data.get("pan_speed_max")),
            tilt_speed_min=_opt_float(data.get("tilt_speed_min")),
            tilt_speed_max=_opt_float(data.get("tilt_speed_max")),
        )
