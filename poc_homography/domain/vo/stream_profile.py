"""Streaming channel profile value object."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from poc_homography.types import Pixels


@dataclass(frozen=True)
class StreamProfile:
    """Video streaming profile for a single channel.

    Attributes:
        channel_id: Streaming channel id (e.g., 101).
        codec: Video codec type (e.g., ``H.264``).
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Maximum frame rate in frames per second (``maxFrameRate`` / 100).
        bitrate_kbps: Upper bitrate cap in kbps.
        quality_control: Quality control type (e.g., ``VBR``).
        transports: Supported streaming transports (e.g., RTSP, HTTP).
    """

    channel_id: int
    codec: str
    width: Pixels
    height: Pixels
    fps: float
    bitrate_kbps: int | None
    quality_control: str | None
    transports: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "channel_id": self.channel_id,
            "codec": self.codec,
            "width": int(self.width),
            "height": int(self.height),
            "fps": self.fps,
            "bitrate_kbps": self.bitrate_kbps,
            "quality_control": self.quality_control,
            "transports": list(self.transports),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamProfile:
        """Create :class:`StreamProfile` from a dictionary."""
        return cls(
            channel_id=int(data["channel_id"]),
            codec=data["codec"],
            width=Pixels(int(data["width"])),
            height=Pixels(int(data["height"])),
            fps=float(data["fps"]),
            bitrate_kbps=int(data["bitrate_kbps"])
            if data.get("bitrate_kbps") is not None
            else None,
            quality_control=data.get("quality_control"),
            transports=list(data.get("transports") or []),
        )
