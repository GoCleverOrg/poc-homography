from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mira_camera import Camera, CameraError, CameraUnsupported, PtzStatus

from poc_homography.domain.vo.camera_capabilities import CameraCapabilities
from poc_homography.domain.vo.camera_preset import CameraPreset
from poc_homography.domain.vo.device_health import DeviceHealth
from poc_homography.domain.vo.device_info import DeviceInfo
from poc_homography.domain.vo.image_optics import (
    ExposureState,
    FocusState,
    ImageOptics,
    IrisState,
    WhiteBalanceState,
)
from poc_homography.domain.vo.ptz_state import PTZState
from poc_homography.domain.vo.stream_profile import StreamProfile
from poc_homography.types import Degrees, FocusSteps, Pixels, Unitless

if TYPE_CHECKING:
    from poc_homography.domain.entities.camera_config import CameraConfig
    from poc_homography.domain.protocols.camera_device import CameraDevice


def _ptz_state(status: PtzStatus) -> PTZState:
    return PTZState(
        pan_raw=Degrees(status.pan),
        tilt_deg=Degrees(status.tilt),
        zoom=Unitless(status.zoom),
    )


def _int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return round(float(value))
    except (TypeError, ValueError):
        return None


def _channel_id(profile_id: str) -> int:
    digits = "".join(ch for ch in str(profile_id) if ch.isdigit())
    return int(digits) if digits else 0


class MiraCameraDevice:
    def __init__(
        self,
        host: str,
        username: str,
        password: str,
        *,
        camera_id: str | None = None,
        vendor: str = "hikvision",
        channel: int = 1,
        timeout: float = 5.0,
    ) -> None:
        self.channel = channel
        self.camera = Camera(
            camera_id or host,
            vendor,
            host,
            username,
            password,
            channel=channel,
            timeout_s=timeout,
        )
        self._last_ptz_state: PTZState | None = None

    @classmethod
    def from_config(cls, camera_config: CameraConfig, *, timeout: float = 5.0) -> MiraCameraDevice:
        if not camera_config.ip_address:
            raise ValueError(f"Camera '{camera_config.name}' has no IP address")
        return cls(
            camera_config.ip_address,
            camera_config.credential.username,
            camera_config.credential.password,
            camera_id=camera_config.name,
            timeout=timeout,
        )

    def get_device_info(self) -> DeviceInfo:
        info = self.camera.device_info()
        return DeviceInfo(
            model=info.get("model") or None,
            serial_number=info.get("serial_number") or None,
            mac_address=info.get("mac_address"),
            firmware_version=info.get("firmware_version") or None,
            device_name=info.get("device_name"),
            device_type=None,
            device_id=None,
            device_description=None,
            encoder_version=None,
            boot_version=None,
            hardware_version=info.get("hardware_version"),
            platform_name=None,
            manufacturer=info.get("vendor"),
        )

    def get_capabilities(self) -> CameraCapabilities:
        limits = self.camera.hikvision.ptz_limits()
        pan, tilt, zoom = limits.get("pan"), limits.get("tilt"), limits.get("zoom")
        if not pan or not tilt or not zoom:
            raise CameraError(
                f"camera {self.camera.id} reported no PTZ limits",
                op="ptz_limits",
                camera=self.camera.id,
            )
        focus = limits.get("focus")
        return CameraCapabilities(
            pan_min=Degrees(pan[0]),
            pan_max=Degrees(pan[1]),
            tilt_min=Degrees(tilt[0]),
            tilt_max=Degrees(tilt[1]),
            zoom_min=Unitless(zoom[0]),
            zoom_max=Unitless(zoom[1]),
            focus_min=FocusSteps(int(focus[0])) if focus else None,
            focus_max=FocusSteps(int(focus[1])) if focus else None,
        )

    def get_health(self) -> DeviceHealth:
        health = self.camera.health()
        if not health["ok"]:
            raise CameraError(
                f"camera {self.camera.id} is unhealthy: {health.get('error') or 'unreachable'}",
                op="health",
                camera=self.camera.id,
            )
        return DeviceHealth(
            uptime_seconds=_int(health.get("uptime_s")) or 0,
            cpu_utilization=_int(health.get("cpu_percent")) or 0,
            memory_usage=_int(health.get("memory_percent")) or 0,
        )

    def get_stream_profiles(self) -> list[StreamProfile]:
        return [
            StreamProfile(
                channel_id=_channel_id(p.get("id", "")),
                codec=p.get("codec") or "",
                width=Pixels(int(p.get("width") or 0)),
                height=Pixels(int(p.get("height") or 0)),
                fps=float(p.get("max_fps") or 0.0),
                bitrate_kbps=None,
                quality_control=None,
                transports=[],
            )
            for p in self.camera.stream_profiles()
        ]

    @property
    def last_ptz_state(self) -> PTZState | None:
        return self._last_ptz_state

    def get_ptz_status(self) -> PTZState:
        state = _ptz_state(self.camera.ptz_status())
        self._last_ptz_state = state
        return state

    def wait_for_stabilization(self, timeout_s: float = 5.0, threshold: float = 0.1) -> PTZState:
        settled = self.camera.wait_settled(
            axes="pose", eps_deg=threshold, eps_zoom=threshold, timeout_s=timeout_s
        )
        if settled.status is None:
            return self.get_ptz_status()
        state = _ptz_state(settled.status)
        self._last_ptz_state = state
        return state

    def move_absolute(
        self,
        pan: float | None = None,
        tilt: float | None = None,
        zoom: float | None = None,
    ) -> PTZState:
        current = self._last_ptz_state or self.get_ptz_status()
        self.camera.move_absolute(
            pan if pan is not None else current.pan_raw,
            tilt if tilt is not None else current.tilt_deg,
            zoom if zoom is not None else current.zoom,
        )
        return self.get_ptz_status()

    def move_relative(
        self,
        pan_delta: float = 0.0,
        tilt_delta: float = 0.0,
        zoom_delta: float = 0.0,
    ) -> PTZState:
        current = self._last_ptz_state or self.get_ptz_status()
        return self.move_absolute(
            pan=current.pan_raw + pan_delta,
            tilt=current.tilt_deg + tilt_delta,
            zoom=current.zoom + zoom_delta,
        )

    def move_continuous(self, pan_speed: int = 0, tilt_speed: int = 0, zoom_speed: int = 0) -> None:
        self.camera.move_continuous(pan_speed / 100.0, tilt_speed / 100.0, zoom_speed / 100.0)

    def stop(self) -> None:
        self.camera.stop()

    def goto_preset(self, preset_id: int) -> None:
        self.camera.goto_preset(preset_id)

    def area_zoom(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.camera.area_zoom(x1, y1, x2, y2)

    def get_optics(self) -> ImageOptics:
        settings = self.camera.image_settings()
        raw: dict[str, str] = settings.get("raw") or {}
        limited = _int(raw.get("FocusConfiguration.focusLimited"))
        try:
            suppress = self.camera.hikvision.image_scalar("exposure", "enabled")
        except CameraUnsupported:
            suppress = None
        return ImageOptics(
            focus=FocusState(
                style=settings.get("focus_mode") or raw.get("FocusConfiguration.focusStyle") or "",
                focus_limited=limited,
            ),
            iris=IrisState(
                level=_int(raw.get("Iris.IrisLevel")) or 0,
                min_level=_int(raw.get("Iris.minIrisLevelLimit")) or 0,
                max_level=_int(raw.get("Iris.maxIrisLevelLimit")) or 0,
            ),
            exposure=ExposureState(
                exposure_type=settings.get("exposure_mode") or "",
                overexpose_suppress=(suppress or "").lower() == "true",
            ),
            white_balance=WhiteBalanceState(
                style=raw.get("WhiteBalance.WhiteBalanceStyle") or "",
                red=_int(raw.get("WhiteBalance.WhiteBalanceRed")) or 0,
                blue=_int(raw.get("WhiteBalance.WhiteBalanceBlue")) or 0,
            ),
        )

    def set_focus(self, focus: int) -> None:
        self.camera.hikvision.move_focus_absolute(focus)

    def list_presets(self) -> list[CameraPreset]:
        return [
            CameraPreset(
                preset_id=p.id,
                name=p.name,
                ptz=PTZState(
                    pan_raw=Degrees(p.pan),
                    tilt_deg=Degrees(p.tilt),
                    zoom=Unitless(p.zoom),
                ),
            )
            for p in self.camera.presets()
            if p.pan is not None and p.tilt is not None and p.zoom is not None
        ]

    def capture_snapshot(self) -> bytes:
        return self.camera.snapshot_jpeg()


if TYPE_CHECKING:

    def _assert_camera_device(client: MiraCameraDevice) -> CameraDevice:
        return client
