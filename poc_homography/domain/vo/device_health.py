"""Device health and lens odometry value objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _opt_int(value: Any) -> int | None:
    return int(value) if value is not None else None


@dataclass(frozen=True)
class LensOdometry:
    """Cumulative lens and dome wear counters.

    Attributes:
        zoom_reverse_times: Zoom motor reversal count.
        zoom_total_steps: Total zoom steps travelled.
        focus_reverse_times: Focus motor reversal count.
        focus_total_steps: Total focus steps travelled.
        iris_shift_times: Iris shift count.
        iris_total_steps: Total iris steps travelled.
        icr_shift_times: IR-cut filter shift count.
        lens_intir_times: Lens internal IR count.
        camera_run_total_time: Total camera run time.
        pan_total_rounds: Total pan rotations of the dome.
        tilt_total_rounds: Total tilt rotations of the dome.
    """

    zoom_reverse_times: int
    zoom_total_steps: int
    focus_reverse_times: int
    focus_total_steps: int
    iris_shift_times: int
    iris_total_steps: int
    icr_shift_times: int
    lens_intir_times: int
    camera_run_total_time: int
    pan_total_rounds: int
    tilt_total_rounds: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "zoom_reverse_times": self.zoom_reverse_times,
            "zoom_total_steps": self.zoom_total_steps,
            "focus_reverse_times": self.focus_reverse_times,
            "focus_total_steps": self.focus_total_steps,
            "iris_shift_times": self.iris_shift_times,
            "iris_total_steps": self.iris_total_steps,
            "icr_shift_times": self.icr_shift_times,
            "lens_intir_times": self.lens_intir_times,
            "camera_run_total_time": self.camera_run_total_time,
            "pan_total_rounds": self.pan_total_rounds,
            "tilt_total_rounds": self.tilt_total_rounds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LensOdometry:
        """Create :class:`LensOdometry` from a dictionary."""
        return cls(
            zoom_reverse_times=int(data["zoom_reverse_times"]),
            zoom_total_steps=int(data["zoom_total_steps"]),
            focus_reverse_times=int(data["focus_reverse_times"]),
            focus_total_steps=int(data["focus_total_steps"]),
            iris_shift_times=int(data["iris_shift_times"]),
            iris_total_steps=int(data["iris_total_steps"]),
            icr_shift_times=int(data["icr_shift_times"]),
            lens_intir_times=int(data["lens_intir_times"]),
            camera_run_total_time=int(data["camera_run_total_time"]),
            pan_total_rounds=int(data["pan_total_rounds"]),
            tilt_total_rounds=int(data["tilt_total_rounds"]),
        )


@dataclass(frozen=True)
class DeviceHealth:
    """Runtime health metrics for a camera device.

    Attributes:
        uptime_seconds: Device uptime in seconds.
        cpu_utilization: CPU utilization percentage.
        memory_usage: Memory usage percentage.
        fan_state: Dome fan state.
        heat_state: Dome heater state.
        total_reboot_count: Cumulative reboot count.
        odometry: Lens and dome wear counters.
    """

    uptime_seconds: int
    cpu_utilization: int
    memory_usage: int
    fan_state: int | None = None
    heat_state: int | None = None
    total_reboot_count: int | None = None
    odometry: LensOdometry | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "uptime_seconds": self.uptime_seconds,
            "cpu_utilization": self.cpu_utilization,
            "memory_usage": self.memory_usage,
            "fan_state": self.fan_state,
            "heat_state": self.heat_state,
            "total_reboot_count": self.total_reboot_count,
            "odometry": self.odometry.to_dict() if self.odometry is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceHealth:
        """Create :class:`DeviceHealth` from a dictionary."""
        return cls(
            uptime_seconds=int(data["uptime_seconds"]),
            cpu_utilization=int(data["cpu_utilization"]),
            memory_usage=int(data["memory_usage"]),
            fan_state=_opt_int(data.get("fan_state")),
            heat_state=_opt_int(data.get("heat_state")),
            total_reboot_count=_opt_int(data.get("total_reboot_count")),
            odometry=LensOdometry.from_dict(data["odometry"]) if data.get("odometry") else None,
        )
