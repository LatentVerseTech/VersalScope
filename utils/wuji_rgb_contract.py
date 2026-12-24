"""Shared path and cadence contract for WUJI RGB streams."""

from __future__ import annotations

from pathlib import Path


CAMERA_TO_VIEW = {
    "cam_head": "ego",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}


def resolve_camera_frequency(
    explicit_frequency: int | None,
    policy_collect_frequency: int,
) -> int:
    """Preserve an explicit sensor rate, falling back to policy cadence."""
    frequency = (
        explicit_frequency
        if explicit_frequency is not None
        else policy_collect_frequency
    )
    frequency = int(frequency)
    if frequency < 1:
        raise ValueError("camera frequency must be positive")
    return frequency


def frame_relative_path(camera_name: str, frame_index: int) -> Path:
    """Return the stable per-view bridge path for one RGB frame."""
    try:
        view_name = CAMERA_TO_VIEW[camera_name]
    except KeyError as exc:
        raise ValueError(f"unsupported policy RGB camera: {camera_name}") from exc
    return Path("views") / view_name / "frames" / f"frame_{frame_index:06d}.png"


def triptych_relative_path(frame_index: int) -> Path:
    """Return the review-only triptych path, separate from policy views."""
    return Path("views") / "triptych" / "frames" / f"frame_{frame_index:06d}.png"


def view_video_path(base_video_path: Path, camera_name: str, tag: str) -> Path:
    """Place an episode MP4 inside its camera-specific view directory."""
    try:
        view_name = CAMERA_TO_VIEW[camera_name]
    except KeyError as exc:
        raise ValueError(f"unsupported policy RGB camera: {camera_name}") from exc
    base_video_path = Path(base_video_path)
    return (
        base_video_path.parent
        / "views"
        / view_name
        / f"{base_video_path.stem}_{tag}.mp4"
    )
