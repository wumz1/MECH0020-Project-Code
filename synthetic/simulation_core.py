"""
Shared physics/simulation helpers used by the synthetic renderer and app engine.

The simulator deliberately separates object motion from image formation: this
file advances the ball state in the camera frame, while the renderer handles how
that state appears in pixels. That separation makes the truth data easier to
compare against PnP estimates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence

import numpy as np

import generate_synthetic_3d as synth


def _parse_vec3(value: Sequence[float] | str, *, unit: bool = False) -> np.ndarray:
    """Parse a vector from either ``x,y,z`` text or a numeric sequence."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("Expected a 3-vector as 'x,y,z'.")
        arr = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    else:
        arr = np.asarray(list(value), dtype=np.float64).reshape(3)
    if unit:
        return synth._unit(arr)
    return arr


def _project_ball_geometry(cam: synth.CameraSpec, K: np.ndarray, t_cm: np.ndarray, radius_cm: float) -> tuple[np.ndarray, float]:
    """Project the ball centre and apparent radius into image coordinates."""
    center_uv = synth.project_points(t_cm.reshape(1, 3), K)[0]
    z_cm = float(t_cm.reshape(3)[2])
    radius_px = float(cam.focal_px) * float(radius_cm) / math.sqrt(max(1e-12, z_cm * z_cm - radius_cm * radius_cm))
    return center_uv.astype(np.float64), float(radius_px)


@dataclass
class TruthFrame:
    """Ground-truth state for one rendered frame."""

    frame_index: int
    time_s: float
    R_cb: np.ndarray
    axis_cam: np.ndarray
    rpm: float
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    t_cm: np.ndarray
    center_px: np.ndarray
    radius_px: float


class BaseSimulator:
    """Base class holding shared ball state and camera geometry."""

    def __init__(self, settings: Dict[str, Any], cam: synth.CameraSpec, K: np.ndarray):
        self.settings = settings
        self.cam = cam
        self.K = K
        self.dt = 1.0 / max(1e-12, float(settings["fps"]))
        z0_cm = synth.solve_camera_distance_cm(
            float(settings["ball"]["radius_cm"]),
            float(settings["camera"]["focal_px"]),
            float(settings["ball"]["radius_px"]),
        )
        xy0 = _parse_vec3(
            [settings["motion"]["position0_xy_m"][0], settings["motion"]["position0_xy_m"][1], z0_cm / 100.0],
            unit=False,
        )
        self.position_m = xy0.astype(np.float64)
        self.velocity_m_s = _parse_vec3(settings["motion"]["velocity_m_s"], unit=False)
        self.gravity_m_s2 = _parse_vec3(settings["motion"].get("gravity_m_s2", [0.0, 0.0, 0.0]), unit=False)
        self.radius_cm = float(settings["ball"]["radius_cm"])
        self.duration_s = float(settings.get("duration_s", 0.0))
        self.frame_index = 0
        self.time_s = 0.0
        initial_rotation = (
            settings.get("spin", {}).get("initial_rotation_cb")
            if isinstance(settings.get("spin"), dict)
            else None
        )
        if initial_rotation is None:
            self.R_cb = np.eye(3, dtype=np.float64)
        else:
            R0 = np.asarray(initial_rotation, dtype=np.float64)
            if R0.shape != (3, 3):
                raise ValueError("spin.initial_rotation_cb must have shape (3,3).")
            self.R_cb = R0.copy()

    def _build_truth(self, axis_cam: np.ndarray, rpm: float) -> TruthFrame:
        """Package the current state into a ``TruthFrame`` before integration."""
        t_cm = self.position_m.reshape(3, 1) * 100.0
        center_px, radius_px = _project_ball_geometry(self.cam, self.K, t_cm, self.radius_cm)
        return TruthFrame(
            frame_index=int(self.frame_index),
            time_s=float(self.time_s),
            R_cb=self.R_cb.copy(),
            axis_cam=synth._unit(axis_cam.copy()),
            rpm=float(rpm),
            position_m=self.position_m.copy(),
            velocity_m_s=self.velocity_m_s.copy(),
            t_cm=t_cm.reshape(3).copy(),
            center_px=center_px.copy(),
            radius_px=float(radius_px),
        )

    def next_frame(self) -> TruthFrame:
        """Return the next truth frame; implemented by concrete simulators."""
        raise NotImplementedError


class ConstantSpinSimulator(BaseSimulator):
    """Simulator for constant angular velocity and constant/accelerated translation."""

    def __init__(self, settings: Dict[str, Any], cam: synth.CameraSpec, K: np.ndarray):
        super().__init__(settings, cam, K)
        self.axis = _parse_vec3(settings["spin"]["axis_cam"], unit=True)
        self.rpm = float(settings["spin"]["rpm"])

    def next_frame(self) -> TruthFrame:
        """Emit the current frame, then advance rotation and translation by one step."""
        truth = self._build_truth(self.axis, self.rpm)
        omega = float(self.rpm) * 2.0 * math.pi / 60.0
        self.R_cb = synth._rodrigues(self.axis, omega * self.dt) @ self.R_cb
        self.position_m = self.position_m + self.velocity_m_s * self.dt
        self.velocity_m_s = self.velocity_m_s + self.gravity_m_s2 * self.dt
        self.frame_index += 1
        self.time_s += self.dt
        return truth


def build_simulator(settings: Dict[str, Any], cam: synth.CameraSpec, K: np.ndarray) -> BaseSimulator:
    """Factory for the currently supported simulator type."""
    return ConstantSpinSimulator(settings, cam, K)
