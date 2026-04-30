#!/usr/bin/env python3
"""
Render and track synthetic 3D ball motion with known ground-truth parameters.

Main pipeline:
1. define camera, ball, spin, and marker-dot geometry,
2. render shaded frames with known 3D pose and motion,
3. detect the ball boundary and coloured marker dots in image space,
4. estimate pose using PnP from known 3D dot locations to measured 2D centroids,
5. recover spin axis, spin rate, velocity, and trajectory from the pose series,
6. export overlays, plots, and summary metrics for the report.

The legacy orthographic and sphere-lift functions are retained for comparison
and experimentation, but the report-facing workflow should use the PnP path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment  # type: ignore
except Exception:
    _linear_sum_assignment = None

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import render_session_helpers as render_helpers
import shared_settings as settings_helpers


@dataclass(frozen=True)
class DotSpec:
    """Known marker-dot definition in the ball/body frame."""

    dot_id: str
    pos_cm: Tuple[float, float, float]
    bgr: Tuple[int, int, int]


@dataclass(frozen=True)
class CameraSpec:
    """Pinhole camera intrinsics used for rendering and PnP."""

    width_px: int
    height_px: int
    focal_px: float
    principal_cx: float
    principal_cy: float


@dataclass(frozen=True)
class BallSpec:
    """Physical and image-space ball parameters for a synthetic scene."""

    radius_cm: float
    radius_px: int
    center_px: Tuple[float, float]
    base_bgr: Tuple[int, int, int]


@dataclass(frozen=True)
class SpinSpec:
    """Constant spin input: camera-frame axis and spin rate."""

    axis_cam: Tuple[float, float, float]  # unit vector in camera frame
    rpm: float


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalise a vector and reject zero-length directions."""
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError("Zero-length vector.")
    return v / n


def _skew(w: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix for a 3-vector."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Build a rotation matrix from an axis-angle rotation."""
    axis = _unit(axis.astype(np.float64))
    K = _skew(axis)
    s = math.sin(angle_rad)
    c = math.cos(angle_rad)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _kabsch_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Returns R that best maps A -> B (least squares), with det(R)=+1.

    A, B: (N, 3) with known correspondences.
    """
    if A.shape != B.shape or A.ndim != 2 or A.shape[1] != 3:
        raise ValueError("A and B must be (N, 3) arrays with same shape.")
    if A.shape[0] < 3:
        raise ValueError("Need at least 3 points for rotation.")

    A0 = A - A.mean(axis=0, keepdims=True)
    B0 = B - B.mean(axis=0, keepdims=True)
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def _icosahedron_unit_vertices() -> np.ndarray:
    """(12, 3) vertices on unit sphere, antipodal pairs => always ~half visible."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            verts.append((0.0, a, b * phi))
            verts.append((a, b * phi, 0.0))
            verts.append((a * phi, 0.0, b))
    V = np.array(verts, dtype=np.float64)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    # De-duplicate (construction above repeats vertices)
    V = np.unique(np.round(V, 12), axis=0)
    if V.shape != (12, 3):
        raise RuntimeError(f"Unexpected vertex count: {V.shape}")
    return V


def _hsv_to_bgr(h: int, s: int = 255, v: int = 255) -> Tuple[int, int, int]:
    """Convert one HSV colour into OpenCV BGR integer order."""
    hsv = np.uint8([[[h % 180, max(0, min(255, s)), max(0, min(255, v))]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _fibonacci_unit_points(n: int) -> np.ndarray:
    """Even-ish unit vectors on a sphere via Fibonacci lattice."""
    nn = int(n)
    if nn <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    ga = math.pi * (3.0 - math.sqrt(5.0))  # golden angle
    pts = np.zeros((nn, 3), dtype=np.float64)
    for i in range(nn):
        y = 1.0 - 2.0 * ((i + 0.5) / float(nn))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        phi = float(i) * ga
        x = math.cos(phi) * r
        z = math.sin(phi) * r
        pts[i, :] = (x, y, z)
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def distinct_bgr_colors(n: int) -> List[Tuple[int, int, int]]:
    """Deterministic, well-separated bright-ish colors for per-dot ID detection.

    We avoid near-white colors (close to the ball surface) and pick from a coarse RGB grid to ensure
    that simple per-channel thresholding does not confuse two dots.
    """
    nn = int(n)
    if nn <= 0:
        return []
    levels = [0, 64, 128, 192, 255]
    candidates: List[Tuple[int, int, int]] = []
    for b in levels:
        for g in levels:
            for r in levels:
                mx = max(b, g, r)
                mn = min(b, g, r)
                if mx != 255:
                    continue
                # Keep dots distinct from the near-white ball surface and maintain contrast.
                if mn > 128:
                    continue
                if (mx - mn) < 128:
                    continue
                if b >= 230 and g >= 230 and r >= 230:
                    continue
                candidates.append((int(b), int(g), int(r)))
    if len(candidates) < nn:
        raise ValueError(f"Not enough distinct colors for n={nn} (have {len(candidates)}).")
    # Greedy max-min selection under L∞ distance for strong separation under inRange() masks.
    selected: List[Tuple[int, int, int]] = []
    seed = (0, 0, 255)
    if seed in candidates:
        selected.append(seed)
        candidates.remove(seed)
    else:
        selected.append(candidates.pop(0))
    while len(selected) < nn:
        best = None
        best_score = -1
        for c in candidates:
            score = min(max(abs(c[0] - s[0]), abs(c[1] - s[1]), abs(c[2] - s[2])) for s in selected)
            if score > best_score:
                best_score = score
                best = c
        if best is None:
            break
        selected.append(best)
        candidates.remove(best)
    return selected[:nn]


def build_dot_layout(radius_cm: float, num_dots: int = 12) -> List[DotSpec]:
    """Place uniquely coloured marker dots on the sphere surface."""
    n = int(num_dots)
    if n < 4:
        raise ValueError("Need at least 4 dots for PnP.")
    if n == 12:
        dirs = _icosahedron_unit_vertices()
    else:
        dirs = _fibonacci_unit_points(n)

    # Rotate the base layout so no dot lies exactly on the perspective horizon (reduces partial clipping
    # artefacts near the rim for many axes of rotation).
    R0 = _rodrigues(np.array([1.0, 0.0, 0.0], dtype=np.float64), math.radians(12.0))
    dirs = (R0 @ dirs.T).T

    colors = distinct_bgr_colors(n)

    dots: List[DotSpec] = []
    for i in range(n):
        pos = (dirs[i] * float(radius_cm)).astype(np.float64)
        dots.append(
            DotSpec(
                dot_id=f"dot_{i:02d}",
                pos_cm=(float(pos[0]), float(pos[1]), float(pos[2])),
                bgr=colors[i],
            )
        )
    return dots


def camera_matrix(cam: CameraSpec) -> np.ndarray:
    """Return the 3x3 pinhole camera intrinsic matrix."""
    return np.array(
        [[cam.focal_px, 0.0, cam.principal_cx], [0.0, cam.focal_px, cam.principal_cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def solve_camera_distance_cm(ball_radius_cm: float, focal_px: float, ball_radius_px: float) -> float:
    """Exact sphere-silhouette relationship for a sphere centered on optical axis."""
    R = float(ball_radius_cm)
    f = float(focal_px)
    r = float(ball_radius_px)
    # r = f * R / sqrt(Z^2 - R^2)  =>  Z = R * sqrt(1 + (f^2 / r^2))
    return R * math.sqrt(1.0 + (f * f) / (r * r))


def translation_for_image_center(cam: CameraSpec, z_cm: float, ball_center_px: Tuple[float, float]) -> np.ndarray:
    """Convert desired image centre and depth into a camera-frame translation."""
    u0, v0 = float(ball_center_px[0]), float(ball_center_px[1])
    X = (u0 - float(cam.principal_cx)) * float(z_cm) / float(cam.focal_px)
    Y = (v0 - float(cam.principal_cy)) * float(z_cm) / float(cam.focal_px)
    return np.array([[X], [Y], [float(z_cm)]], dtype=np.float64)


def precompute_ball_base_image(ball: BallSpec, cam: CameraSpec) -> np.ndarray:
    """Precompute a shaded sphere base image (dots drawn per-frame)."""
    h, w = int(cam.height_px), int(cam.width_px)
    cx, cy = float(ball.center_px[0]), float(ball.center_px[1])
    R = float(ball.radius_px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = xx - cx
    y = yy - cy
    rr2 = x * x + y * y
    inside = rr2 <= (R * R)

    img = np.zeros((h, w, 3), dtype=np.float64)
    bg = np.array([18.0, 18.0, 18.0], dtype=np.float64)  # dark background
    img[:, :] = bg

    z = np.zeros_like(x)
    z[inside] = np.sqrt(np.maximum(0.0, (R * R) - rr2[inside]))
    n = np.zeros((h, w, 3), dtype=np.float64)
    n[..., 0] = 0.0
    n[..., 1] = 0.0
    n[..., 2] = 0.0
    n[inside, 0] = x[inside] / R
    n[inside, 1] = y[inside] / R
    n[inside, 2] = z[inside] / R

    light = _unit(np.array([-0.35, -0.25, 0.90], dtype=np.float64))
    view = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    half = _unit(light + view)

    ndotl = np.clip((n @ light).reshape(h, w), 0.0, 1.0)
    ndoth = np.clip((n @ half).reshape(h, w), 0.0, 1.0)

    ambient = 0.35
    diffuse = 0.65 * ndotl
    spec = 0.20 * (ndoth ** 50.0)
    shade = np.clip(ambient + diffuse + spec, 0.0, 1.0)

    base = np.array(ball.base_bgr, dtype=np.float64)
    for c in range(3):
        img[..., c] = np.where(inside, base[c] * shade, img[..., c])

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def ball_silhouette_mask(ball: BallSpec, cam: CameraSpec) -> np.ndarray:
    """Create a binary mask for the visible ball disc."""
    h, w = int(cam.height_px), int(cam.width_px)
    cx, cy = float(ball.center_px[0]), float(ball.center_px[1])
    R = float(ball.radius_px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = xx - cx
    y = yy - cy
    inside = (x * x + y * y) <= (R * R)
    return (inside.astype(np.uint8) * 255).astype(np.uint8)


def render_dynamic_ball_base(
    cam: CameraSpec,
    center_px: Tuple[float, float],
    radius_px: float,
    base_bgr: Tuple[int, int, int],
    supersample: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render the shaded ball body at a possibly moving image centre."""
    ss = max(1, int(supersample))
    h = int(cam.height_px) * ss
    w = int(cam.width_px) * ss
    cx = float(center_px[0]) * ss
    cy = float(center_px[1]) * ss
    radius = max(2.0, float(radius_px) * ss)

    img = np.full((h, w, 3), 18, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    x1 = max(0, int(math.floor(cx - radius - 2.0)))
    x2 = min(w, int(math.ceil(cx + radius + 3.0)))
    y1 = max(0, int(math.floor(cy - radius - 2.0)))
    y2 = min(h, int(math.ceil(cy + radius + 3.0)))
    if x2 <= x1 or y2 <= y1:
        if ss == 1:
            return img, mask
        return (
            cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
            cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
        )

    yy, xx = np.mgrid[y1:y2, x1:x2].astype(np.float64)
    x = xx - cx
    y = yy - cy
    rr2 = x * x + y * y
    inside = rr2 <= (radius * radius)
    if not np.any(inside):
        if ss == 1:
            return img, mask
        return (
            cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
            cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
        )

    z = np.zeros_like(x)
    z[inside] = np.sqrt(np.maximum(0.0, radius * radius - rr2[inside]))
    n = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.float64)
    n[inside, 0] = x[inside] / radius
    n[inside, 1] = y[inside] / radius
    n[inside, 2] = z[inside] / radius

    light = _unit(np.array([-0.35, -0.25, 0.90], dtype=np.float64))
    view = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    half = _unit(light + view)
    ndotl = np.clip((n @ light).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    ndoth = np.clip((n @ half).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    shade = np.clip(0.35 + 0.65 * ndotl + 0.20 * (ndoth ** 50.0), 0.0, 1.0)

    patch = np.full((y2 - y1, x2 - x1, 3), 18, dtype=np.float64)
    base = np.array(base_bgr, dtype=np.float64)
    for c in range(3):
        patch[..., c] = np.where(inside, base[c] * shade, patch[..., c])
    img[y1:y2, x1:x2] = np.clip(patch, 0.0, 255.0).astype(np.uint8)
    mask[y1:y2, x1:x2] = (inside.astype(np.uint8) * 255).astype(np.uint8)

    if ss == 1:
        return img, mask
    return (
        cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
        cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
    )


def project_points(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """points_cam: (N,3) => (N,2) in pixel coords (float)."""
    X = points_cam[:, 0]
    Y = points_cam[:, 1]
    Z = points_cam[:, 2]
    eps = 1e-9
    Z = np.where(np.abs(Z) < eps, eps, Z)
    u = (K[0, 0] * X / Z) + K[0, 2]
    v = (K[1, 1] * Y / Z) + K[1, 2]
    return np.stack([u, v], axis=1)


def render_frame(
    base_img: np.ndarray,
    sphere_mask: np.ndarray,
    dot_specs: Sequence[DotSpec],
    R_cb: np.ndarray,
    t_cm: np.ndarray,
    cam: CameraSpec,
    K: np.ndarray,
    dot_radius_cm: float,
) -> np.ndarray:
    """Draw visible marker dots onto a rendered ball frame."""
    img = base_img.copy()
    t = t_cm.reshape(3).astype(np.float64)
    dot_r = float(dot_radius_cm)
    fp_shift = 4
    fp_scale = 1 << fp_shift

    for d in dot_specs:
        p_ball = np.array(d.pos_cm, dtype=np.float64)
        p_rel = (R_cb @ p_ball).reshape(3)
        P_cam = p_rel + t
        n_cam = p_rel / max(1e-12, float(np.linalg.norm(p_rel)))

        # Visible iff surface faces the camera: n · (camera - P) > 0 => n · (-P) > 0.
        if float(np.dot(n_cam, -P_cam)) <= 0.0:
            continue

        # Project dot centre
        uv = project_points(P_cam.reshape(1, 3), K)[0]
        u0, v0 = float(uv[0]), float(uv[1])

        Z = float(P_cam[2])
        if Z <= 1e-6:
            continue

        f = float(cam.focal_px)
        X = float(P_cam[0])
        Y = float(P_cam[1])

        # Tangent basis on the sphere at this dot
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(ref, n_cam))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u3 = np.cross(ref, n_cam)
        u3 = u3 / max(1e-12, float(np.linalg.norm(u3)))
        v3 = np.cross(n_cam, u3)

        # Jacobian of pinhole projection at P_cam
        invZ = 1.0 / Z
        invZ2 = invZ * invZ
        J = np.array(
            [[f * invZ, 0.0, -f * X * invZ2], [0.0, f * invZ, -f * Y * invZ2]],
            dtype=np.float64,
        )

        a2 = J @ (dot_r * u3)
        b2 = J @ (dot_r * v3)
        M = np.stack([a2, b2], axis=1)  # 2x2

        U, S, _ = np.linalg.svd(M)
        ax = float(S[0])
        ay = float(S[1])
        if not (math.isfinite(ax) and math.isfinite(ay)) or ax <= 0.2 or ay <= 0.2:
            continue
        angle_deg = math.degrees(math.atan2(float(U[1, 0]), float(U[0, 0])))

        # Subpixel dot rendering via fixed-point coordinates (avoids quantising centres to whole pixels).
        center_fp = (int(round(u0 * fp_scale)), int(round(v0 * fp_scale)))
        axes_fp = (max(1, int(round(ax * fp_scale))), max(1, int(round(ay * fp_scale))))
        border_axes_fp = (
            max(1, int(round(ax * 1.35 * fp_scale))),
            max(1, int(round(ay * 1.35 * fp_scale))),
        )

        cv2.ellipse(
            img,
            center_fp,
            border_axes_fp,
            angle_deg,
            0,
            360,
            (0, 0, 0),
            thickness=-1,
            lineType=cv2.LINE_8,
            shift=fp_shift,
        )
        cv2.ellipse(
            img,
            center_fp,
            axes_fp,
            angle_deg,
            0,
            360,
            d.bgr,
            thickness=-1,
            lineType=cv2.LINE_8,
            shift=fp_shift,
        )
    # Clip dot drawings to the sphere silhouette (avoids pixels spilling outside the ball).
    outside = sphere_mask == 0
    img[outside] = base_img[outside]
    return img


def visible_dots_for_pose(
    R_cb: np.ndarray,  # rotation from ball->camera
    t_cm: np.ndarray,  # (3,1)
    dots: Sequence[DotSpec],
    eps: float = 0.0,
) -> List[DotSpec]:
    """Return dots whose surface normals face the camera for the current pose."""
    visible = []
    for d in dots:
        p = np.array(d.pos_cm, dtype=np.float64)
        p_rel = R_cb @ p  # point relative to centre, in camera frame
        P_cam = p_rel + t_cm.reshape(3)  # absolute point in camera frame
        n_cam = p_rel / float(np.linalg.norm(p_rel))
        # Perspective-correct visibility: surface faces camera if n · (camera - P) > 0.
        # Here camera is at origin => n · (-P) > 0.
        if float(np.dot(n_cam, -P_cam)) >= float(eps):
            visible.append(d)
    return visible


def generate_sequence(
    out_dir: Path,
    cam: CameraSpec,
    ball: BallSpec,
    spin: SpinSpec,
    fps: float,
    duration_s: float,
    dot_radius_cm: float,
    dot_layout: Sequence[DotSpec],
    supersample: int = 2,
    write_video: bool = True,
    video_fps: Optional[float] = 30.0,
    velocity_m_s: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> Dict[str, object]:
    """Render a complete synthetic video and return paths/ground-truth arrays."""
    import simulation_core as simcore

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Clean old frames so reruns with different durations don't mix data.
    for old in frames_dir.glob("frame_*.png"):
        try:
            old.unlink()
        except Exception:
            pass

    ss = max(1, int(supersample))
    cam_hi = CameraSpec(
        width_px=int(cam.width_px) * ss,
        height_px=int(cam.height_px) * ss,
        focal_px=float(cam.focal_px) * ss,
        principal_cx=float(cam.principal_cx) * ss,
        principal_cy=float(cam.principal_cy) * ss,
    )
    ball_hi = BallSpec(
        radius_cm=float(ball.radius_cm),
        radius_px=int(ball.radius_px) * ss,
        center_px=(float(ball.center_px[0]) * ss, float(ball.center_px[1]) * ss),
        base_bgr=ball.base_bgr,
    )

    K = camera_matrix(cam)
    dist = np.zeros((4, 1), dtype=np.float64)

    axis = _unit(np.array(spin.axis_cam, dtype=np.float64))
    rpm = float(spin.rpm)
    omega = rpm * 2.0 * math.pi / 60.0
    velocity_vec_m_s = np.asarray(list(velocity_m_s), dtype=np.float64).reshape(3)

    z_cm = solve_camera_distance_cm(ball.radius_cm, cam.focal_px, float(ball.radius_px))
    t_cm0 = translation_for_image_center(cam, z_cm=z_cm, ball_center_px=ball.center_px)
    sim_settings = {
        "mode": "constant",
        "fps": float(fps),
        "duration_s": float(duration_s),
        "camera": {
            "width_px": int(cam.width_px),
            "height_px": int(cam.height_px),
            "focal_px": float(cam.focal_px),
        },
        "ball": {
            "radius_cm": float(ball.radius_cm),
            "radius_px": int(ball.radius_px),
        },
        "spin": {
            "axis_cam": [float(axis[0]), float(axis[1]), float(axis[2])],
            "rpm": float(rpm),
        },
        "motion": {
            "position0_xy_m": [float(t_cm0[0, 0]) / 100.0, float(t_cm0[1, 0]) / 100.0],
            "velocity_m_s": [float(velocity_vec_m_s[0]), float(velocity_vec_m_s[1]), float(velocity_vec_m_s[2])],
            "gravity_m_s2": [0.0, 0.0, 0.0],
        },
    }
    sim = simcore.build_simulator(sim_settings, cam, K)

    base_img_hi = precompute_ball_base_image(ball_hi, cam_hi)
    base_img = cv2.resize(base_img_hi, (cam.width_px, cam.height_px), interpolation=cv2.INTER_AREA)
    sphere_mask = ball_silhouette_mask(ball, cam)
    n_frames = int(round(float(duration_s) * float(fps)))
    n_frames = max(2, n_frames)

    dot_radius_px_ref = float(cam.focal_px) * float(dot_radius_cm) / float(z_cm)
    dot_radius_px = max(2, int(round(dot_radius_px_ref)))

    # Video writer (optional)
    writer = None
    video_path = None
    if write_video:
        fps_out = float(video_fps) if video_fps else float(fps)
        fps_out = max(1.0, fps_out)
        writer, video_path = render_helpers.open_video_writer_with_path(out_dir / "preview.mp4", fps_out, (cam.width_px, cam.height_px))

    gt_rows = []
    vis_counts = []
    moving_ball = bool(np.linalg.norm(velocity_vec_m_s) > 1e-12)
    for i in range(n_frames):
        truth = sim.next_frame()
        t_s = float(truth.time_s)
        R_cb = np.asarray(truth.R_cb, dtype=np.float64)
        t_cm = np.asarray(truth.t_cm, dtype=np.float64).reshape(3, 1)

        visible = visible_dots_for_pose(R_cb=R_cb, t_cm=t_cm, dots=dot_layout, eps=1e-9)
        vis_counts.append(len(visible))

        if moving_ball:
            frame_base, frame_mask = render_dynamic_ball_base(
                cam,
                center_px=(float(truth.center_px[0]), float(truth.center_px[1])),
                radius_px=float(truth.radius_px),
                base_bgr=ball.base_bgr,
                supersample=ss,
            )
        else:
            frame_base, frame_mask = base_img, sphere_mask

        frame = render_frame(
            frame_base,
            sphere_mask=frame_mask,
            dot_specs=dot_layout,
            R_cb=R_cb,
            t_cm=t_cm,
            cam=cam,
            K=K,
            dot_radius_cm=float(dot_radius_cm),
        )
        frame_name = f"frame_{i:06d}.png"
        cv2.imwrite(str(frames_dir / frame_name), frame)
        if writer is not None:
            if video_fps and float(video_fps) > 0.0:
                # Downsample frames for preview video to keep file sizes manageable.
                step = max(1, int(round(float(fps) / float(video_fps))))
                if i % step == 0:
                    writer.write(frame)
            else:
                writer.write(frame)

        rvec, _ = cv2.Rodrigues(R_cb)
        gt_rows.append(
            {
                "frame": frame_name,
                "frame_idx": i,
                "time_s": t_s,
                "rpm_true": float(truth.rpm),
                "omega_true_rad_s": float(truth.rpm) * 2.0 * math.pi / 60.0,
                "axis_x_true": float(truth.axis_cam[0]),
                "axis_y_true": float(truth.axis_cam[1]),
                "axis_z_true": float(truth.axis_cam[2]),
                "rvec_x_true": float(rvec[0, 0]),
                "rvec_y_true": float(rvec[1, 0]),
                "rvec_z_true": float(rvec[2, 0]),
                "tvec_x_true": float(truth.t_cm[0]),
                "tvec_y_true": float(truth.t_cm[1]),
                "tvec_z_true": float(truth.t_cm[2]),
                "center_u_true": float(truth.center_px[0]),
                "center_v_true": float(truth.center_px[1]),
                "radius_px_true": float(truth.radius_px),
                "velocity_x_m_s_true": float(truth.velocity_m_s[0]),
                "velocity_y_m_s_true": float(truth.velocity_m_s[1]),
                "velocity_z_m_s_true": float(truth.velocity_m_s[2]),
                "visible_dots": int(len(visible)),
            }
        )

    if writer is not None:
        writer.release()

    params = {
        "fps": float(fps),
        "width_px": int(cam.width_px),
        "height_px": int(cam.height_px),
        "focal_px": float(cam.focal_px),
        "principal_cx": float(cam.principal_cx),
        "principal_cy": float(cam.principal_cy),
        "ball_radius_cm": float(ball.radius_cm),
        "ball_radius_px": int(ball.radius_px),
        "ball_center_px": [float(ball.center_px[0]), float(ball.center_px[1])],
        "camera_tvec_cm": [float(t_cm0[0, 0]), float(t_cm0[1, 0]), float(t_cm0[2, 0])],
        "velocity_m_s": [float(velocity_vec_m_s[0]), float(velocity_vec_m_s[1]), float(velocity_vec_m_s[2])],
        "spin_axis_cam": [float(axis[0]), float(axis[1]), float(axis[2])],
        "spin_rpm": float(rpm),
        "dot_radius_cm": float(dot_radius_cm),
        "supersample": int(ss),
        "dot_layout": [
            {"dot_id": d.dot_id, "pos_cm": list(d.pos_cm), "bgr": list(map(int, d.bgr))} for d in dot_layout
        ],
    }
    (out_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (out_dir / "gt_pose.json").write_text(json.dumps(gt_rows, indent=2), encoding="utf-8")

    return {
        "params": params,
        "gt_rows": gt_rows,
        "frames_dir": str(frames_dir),
        "video_path": str(video_path) if video_path else None,
        "visible_counts": vis_counts,
        "dot_radius_px": dot_radius_px,
    }


def fit_circle_ls(contour: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares circle fit used after segmentation/RANSAC selects boundary points."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if pts.shape[0] < 6:
        raise ValueError("Need at least 6 points for circle fit.")
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    b = -(x * x + y * y)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    xc = -D / 2.0
    yc = -E / 2.0
    r2 = float(xc * xc + yc * yc - F)
    r2 = max(0.0, r2)
    return float(xc), float(yc), float(math.sqrt(r2))


def _circle_from_3pts(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Return the circle through three points, or ``None`` for degenerate triples."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])

    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return None

    u1 = x1 * x1 + y1 * y1
    u2 = x2 * x2 + y2 * y2
    u3 = x3 * x3 + y3 * y3
    cx = (u1 * (y2 - y3) + u2 * (y3 - y1) + u3 * (y1 - y2)) / d
    cy = (u1 * (x3 - x2) + u2 * (x1 - x3) + u3 * (x2 - x1)) / d
    r = math.hypot(cx - x1, cy - y1)
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)) or r <= 1e-6:
        return None
    return float(cx), float(cy), float(r)


def fit_circle_ransac(
    contour: np.ndarray,
    n_iter: int = 220,
    inlier_thresh_px: float = 3.0,
    max_pts: int = 2500,
) -> Tuple[float, float, float]:
    """Robustly fit the ball circle by sampling 3-point hypotheses."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if pts.shape[0] < 20:
        return fit_circle_ls(contour)

    # Subsample uniformly to keep runtime bounded on very large contours.
    if pts.shape[0] > int(max_pts):
        step = max(1, int(round(float(pts.shape[0]) / float(max_pts))))
        pts = pts[::step, :]

    rng = np.random.default_rng(1)
    n = int(pts.shape[0])

    best = None
    best_inliers = None
    best_count = 0

    thr = float(inlier_thresh_px)
    for _ in range(int(max(1, n_iter))):
        idx = rng.choice(n, size=3, replace=False)
        cand = _circle_from_3pts(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        if cand is None:
            continue
        cx, cy, r = cand
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inliers = d <= thr
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count = cnt
            best = cand
            best_inliers = inliers
            if best_count >= int(0.92 * n):
                break

    if best is None or best_inliers is None or best_count < 12:
        return fit_circle_ls(contour)

    pts_in = pts[best_inliers, :].reshape(-1, 1, 2)
    if pts_in.shape[0] < 6:
        return fit_circle_ls(contour)
    return fit_circle_ls(pts_in)


def _detect_ball_circle_hough(gray: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Fallback detector for real frames where threshold segmentation leaks into the background."""
    h, w = gray.shape[:2]
    scale = 1.0
    work = gray
    max_dim = max(h, w)
    if max_dim > 960:
        scale = 960.0 / float(max_dim)
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    work = cv2.medianBlur(work, 9)
    min_radius = max(12, int(0.06 * min(work.shape[:2])))
    max_radius = max(min_radius + 5, int(0.34 * min(work.shape[:2])))
    circles = cv2.HoughCircles(
        work,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(40.0, 0.18 * min(work.shape[:2])),
        param1=80.0,
        param2=35.0,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None or circles.size == 0:
        return None
    candidates = np.asarray(circles[0], dtype=np.float64)
    best = None
    best_score = -float("inf")
    yy, xx = np.mgrid[0 : work.shape[0], 0 : work.shape[1]]
    for cx_s, cy_s, r_s in candidates:
        if r_s <= 1.0:
            continue
        dist = np.sqrt((xx.astype(np.float64) - cx_s) ** 2 + (yy.astype(np.float64) - cy_s) ** 2)
        inner = dist <= 0.92 * r_s
        outer = (dist >= 1.08 * r_s) & (dist <= 1.28 * r_s)
        if not np.any(inner) or not np.any(outer):
            continue
        contrast = float(np.mean(work[inner])) - float(np.mean(work[outer]))
        circular_margin = min(cx_s, cy_s, work.shape[1] - cx_s, work.shape[0] - cy_s) / max(r_s, 1.0)
        score = contrast + 8.0 * circular_margin
        if score > best_score:
            best_score = score
            best = (float(cx_s) / scale, float(cy_s) / scale, float(r_s) / scale)
    return best


def detect_ball_circle(frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Detect the ball silhouette as an image-space circle."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Phone recordings can introduce bright banding/moire in the dark background.
    # A fixed threshold can incorrectly include much of the background; use Otsu instead.
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return _detect_ball_circle_hough(gray)

    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 2000.0:
        return None

    # Quick sanity: the ball should be a moderate fraction of the frame, not almost everything.
    h, w = gray.shape[:2]
    frame_area = float(h * w)
    if frame_area > 0.0 and area > 0.92 * frame_area:
        return _detect_ball_circle_hough(gray)

    try:
        cx, cy, r = fit_circle_ransac(c)
    except Exception:
        (cx, cy), r = cv2.minEnclosingCircle(c)
    if r <= 1e-3 or not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
        return _detect_ball_circle_hough(gray)

    # Clamp obviously bogus radii (e.g., when background leaks into the mask).
    max_r = 0.55 * float(min(h, w))
    if float(r) > max_r:
        return _detect_ball_circle_hough(gray)

    return float(cx), float(cy), float(r)


def refine_center_weighted_bgr(
    frame_bgr: np.ndarray,
    target_bgr: Tuple[int, int, int],
    init_xy: Tuple[float, float],
    roi_half: int = 22,
    dist_thresh: float = 200.0,
) -> Optional[Tuple[float, float]]:
    """Refine a blob centre using a soft color-distance weighting in a small ROI.

    This improves stability when dots are antialiased (e.g., via render supersampling + downsample),
    giving subpixel centres without relying on contour quantisation.
    """
    h, w = frame_bgr.shape[:2]
    u0, v0 = float(init_xy[0]), float(init_xy[1])
    if not (math.isfinite(u0) and math.isfinite(v0)):
        return None
    x0 = int(round(u0))
    y0 = int(round(v0))
    rh = int(max(6, roi_half))
    x1 = max(0, x0 - rh)
    x2 = min(w, x0 + rh + 1)
    y1 = max(0, y0 - rh)
    y2 = min(h, y0 + rh + 1)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None

    roi = frame_bgr[y1:y2, x1:x2].astype(np.float64)
    cb, cg, cr = map(float, target_bgr)
    diff0 = roi[..., 0] - cb
    diff1 = roi[..., 1] - cg
    diff2 = roi[..., 2] - cr
    dist2 = diff0 * diff0 + diff1 * diff1 + diff2 * diff2

    thr2 = float(dist_thresh) * float(dist_thresh)
    wts = np.clip(thr2 - dist2, 0.0, None)
    if float(np.sum(wts)) <= 1e-9:
        return None

    # Spatial weighting around the initial centre reduces background influence.
    sigma = float(rh) / 2.2
    sigma = max(1.5, sigma)
    xs = (np.arange(x1, x2, dtype=np.float64) - u0) / sigma
    ys = (np.arange(y1, y2, dtype=np.float64) - v0) / sigma
    gx = np.exp(-0.5 * xs * xs)
    gy = np.exp(-0.5 * ys * ys)
    wts = wts * gy[:, None] * gx[None, :]
    sum_w = float(np.sum(wts))
    if sum_w <= 1e-9:
        return None

    col_sum = np.sum(wts, axis=0)
    row_sum = np.sum(wts, axis=1)
    cx = float(np.dot(col_sum, np.arange(x1, x2, dtype=np.float64)) / sum_w)
    cy = float(np.dot(row_sum, np.arange(y1, y2, dtype=np.float64)) / sum_w)
    return cx, cy


def detect_dot_centers_bgr(
    frame_bgr: np.ndarray,
    dot_layout: Sequence[DotSpec],
    tol: int = 8,
    roi_mask: Optional[np.ndarray] = None,
    guide_centres: Optional[Dict[str, Tuple[float, float]]] = None,
    guide_radius_px: Optional[float] = None,
) -> Dict[str, Tuple[float, float]]:
    """Detect coloured marker centres when dot IDs are known by colour."""
    centres: Dict[str, Tuple[float, float]] = {}
    h, w = frame_bgr.shape[:2]
    guide_r = float(guide_radius_px) if guide_radius_px is not None else 0.0
    for d in dot_layout:
        b, g, r = map(int, d.bgr)
        lo = np.array([max(0, b - tol), max(0, g - tol), max(0, r - tol)], dtype=np.uint8)
        hi = np.array([min(255, b + tol), min(255, g + tol), min(255, r + tol)], dtype=np.uint8)

        x_off = 0
        y_off = 0
        frame_patch = frame_bgr
        roi_patch = roi_mask
        if guide_centres is not None and d.dot_id in guide_centres and guide_r > 1.0:
            u0, v0 = guide_centres[d.dot_id]
            if math.isfinite(float(u0)) and math.isfinite(float(v0)):
                x0 = int(round(float(u0)))
                y0 = int(round(float(v0)))
                rr = int(round(guide_r))
                x1 = max(0, x0 - rr)
                x2 = min(w, x0 + rr + 1)
                y1 = max(0, y0 - rr)
                y2 = min(h, y0 + rr + 1)
                if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                    frame_patch = frame_bgr[y1:y2, x1:x2]
                    if roi_mask is not None:
                        roi_patch = roi_mask[y1:y2, x1:x2]
                    x_off = x1
                    y_off = y1

        mask = cv2.inRange(frame_patch, lo, hi)
        if roi_patch is not None:
            mask = cv2.bitwise_and(mask, mask, mask=roi_patch)

        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            continue

        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
        valid = np.where(areas >= 6)[0]
        if valid.size == 0:
            continue

        # If we have a guide location, keep the blob whose centroid is closest to it; otherwise use largest area.
        idx = None
        if guide_centres is not None and d.dot_id in guide_centres and guide_r > 1.0:
            u0, v0 = guide_centres[d.dot_id]
            if math.isfinite(float(u0)) and math.isfinite(float(v0)):
                u0 = float(u0) - float(x_off)
                v0 = float(v0) - float(y_off)
                cc = centroids[valid + 1, :]
                d2 = (cc[:, 0] - u0) ** 2 + (cc[:, 1] - v0) ** 2
                j = int(valid[int(np.argmin(d2))]) + 1
                idx = j
        if idx is None:
            idx = int(valid[int(np.argmax(areas[valid]))]) + 1

        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area <= 6.0:
            continue
        cx, cy = centroids[idx]
        cx = float(cx) + float(x_off)
        cy = float(cy) + float(y_off)
        # Subpixel ellipse-fit for stable centres (works best when dots are not heavily clipped).
        if area >= 20.0:
            blob = (labels == idx).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if len(c) >= 5:
                    try:
                        (ex, ey), _, _ = cv2.fitEllipse(c)
                        cx, cy = float(ex) + float(x_off), float(ey) + float(y_off)
                    except Exception:
                        pass
        refined = refine_center_weighted_bgr(frame_bgr, d.bgr, (cx, cy))
        centres[d.dot_id] = refined if refined is not None else (cx, cy)
    return centres


def detect_dot_centers_blob(
    frame_bgr: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[float, float]]:
    """Detect coloured dot blobs without attempting to identify them.

    This is intended for real/phone footage where colour-ID correspondences may be unreliable. The output IDs are
    per-frame (not track IDs) and should only be used for visualisation / set-based tracking.
    """
    h, w = frame_bgr.shape[:2]
    if roi_mask is None:
        roi = np.full((h, w), 255, dtype=np.uint8)
    else:
        roi = roi_mask.astype(np.uint8)

    # Segment "not ball surface" regions in Lab a/b space (robust to global tints and shading on the ball).
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    _mean_l, mean_a, mean_b, _ = cv2.mean(lab, mask=roi)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)
    d = np.sqrt((a - float(mean_a)) ** 2 + (b - float(mean_b)) ** 2).astype(np.float32)

    d_roi = d[roi > 0].reshape(-1)
    if d_roi.size == 0:
        return {}

    stride = max(1, int(d_roi.size // 50_000))
    samp = d_roi[::stride]
    q95, q99 = np.percentile(samp, [95.0, 99.0])
    thr = float(q95 + 0.35 * (q99 - q95))
    thr = float(np.clip(thr, 18.0, 80.0))

    mask = (d > thr).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, mask, mask=roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return {}

    blobs = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw <= 2 or bh <= 2:
            continue
        aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        if aspect > 2.8:
            continue
        fill = float(area) / float(bw * bh)
        if fill < 0.18:
            continue
        cx, cy = centroids[idx]
        if not (math.isfinite(float(cx)) and math.isfinite(float(cy))):
            continue

        # Subpixel ellipse-fit for stable centres (works best when dots are not heavily clipped).
        cx_f = float(cx)
        cy_f = float(cy)
        blob = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8) * 255
        if area >= 20:
            cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if len(c) >= 5:
                    try:
                        (ex, ey), _, _ = cv2.fitEllipse(c)
                        cx_f = float(ex) + float(x)
                        cy_f = float(ey) + float(y)
                    except Exception:
                        pass

        # Refine centre using the blob's *measured* mean colour (independent of dot_layout colours).
        try:
            roi_bgr = frame_bgr[y : y + bh, x : x + bw]
            m_er = cv2.erode(blob, np.ones((3, 3), np.uint8), iterations=1)
            if int(cv2.countNonZero(m_er)) < 30:
                m_er = blob
            mb, mg, mr, _ = cv2.mean(roi_bgr, mask=m_er)
            target = (int(round(mb)), int(round(mg)), int(round(mr)))
            refined = refine_center_weighted_bgr(frame_bgr, target, (cx_f, cy_f))
            if refined is not None:
                cx_f, cy_f = float(refined[0]), float(refined[1])
        except Exception:
            pass
        blobs.append((area, cx_f, cy_f))

    if not blobs:
        return {}

    # Stable ordering for overlay/debug: largest blobs first, then spatial tie-break.
    blobs.sort(key=lambda t: (-int(t[0]), float(t[1]), float(t[2])))
    centres: Dict[str, Tuple[float, float]] = {}
    for i, (_area, cx, cy) in enumerate(blobs):
        centres[f"blob_{i:03d}"] = (float(cx), float(cy))
    return centres


def _detect_dot_blob_candidates(
    frame_bgr: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, object]]:
    """Segment candidate dot blobs without assigning identities."""
    h, w = frame_bgr.shape[:2]
    if roi_mask is None:
        roi = np.full((h, w), 255, dtype=np.uint8)
    else:
        roi = roi_mask.astype(np.uint8)

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    _mean_l, mean_a, mean_b, _ = cv2.mean(lab, mask=roi)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)
    d = np.sqrt((a - float(mean_a)) ** 2 + (b - float(mean_b)) ** 2).astype(np.float32)

    d_roi = d[roi > 0].reshape(-1)
    if d_roi.size == 0:
        return []
    stride = max(1, int(d_roi.size // 50_000))
    samp = d_roi[::stride]
    q95, q99 = np.percentile(samp, [95.0, 99.0])
    thr = float(q95 + 0.35 * (q99 - q95))
    thr = float(np.clip(thr, 18.0, 80.0))

    mask = (d > thr).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, mask, mask=roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []

    blobs: List[Dict[str, object]] = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw <= 2 or bh <= 2:
            continue
        aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        if aspect > 2.8:
            continue
        fill = float(area) / float(max(1, bw * bh))
        if fill < 0.18:
            continue
        cx, cy = centroids[idx]
        if not (math.isfinite(float(cx)) and math.isfinite(float(cy))):
            continue

        cx_f = float(cx)
        cy_f = float(cy)
        blob = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8) * 255
        if area >= 20:
            cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if len(c) >= 5:
                    try:
                        (ex, ey), _, _ = cv2.fitEllipse(c)
                        cx_f = float(ex) + float(x)
                        cy_f = float(ey) + float(y)
                    except Exception:
                        pass

        roi_bgr = frame_bgr[y : y + bh, x : x + bw]
        m_er = cv2.erode(blob, np.ones((3, 3), np.uint8), iterations=1)
        if int(cv2.countNonZero(m_er)) < 30:
            m_er = blob
        mean_bgr = cv2.mean(roi_bgr, mask=m_er)[:3]
        mean_lab = cv2.mean(lab[y : y + bh, x : x + bw], mask=m_er)[:3]
        blobs.append(
            {
                "blob_id": int(idx),
                "uv": (float(cx_f), float(cy_f)),
                "area": float(area),
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "mean_bgr": tuple(float(v) for v in mean_bgr),
                "mean_lab": tuple(float(v) for v in mean_lab),
            }
        )
    blobs.sort(key=lambda item: (-float(item["area"]), float(item["uv"][0]), float(item["uv"][1])))
    return blobs


def _project_visible_dot_guides(
    R_cb: np.ndarray,
    t_cm: np.ndarray,
    dot_layout: Sequence[DotSpec],
    K: np.ndarray,
    width_px: int,
    height_px: int,
    view_cos_min: float = 0.02,
) -> Tuple[List[DotSpec], Dict[str, Tuple[float, float]]]:
    """Project currently visible model dots to guide image-space assignment."""
    visible: List[DotSpec] = []
    guide: Dict[str, Tuple[float, float]] = {}
    t_vec = np.asarray(t_cm, dtype=np.float64).reshape(3, 1)
    for dot in dot_layout:
        p_body = np.asarray(dot.pos_cm, dtype=np.float64).reshape(3, 1)
        p_cam = R_cb @ p_body + t_vec
        surf_rel = p_cam.reshape(3) - t_vec.reshape(3)
        view_cos = float(
            np.dot(surf_rel, -p_cam.reshape(3))
            / (max(1.0e-12, np.linalg.norm(surf_rel)) * max(1.0e-12, np.linalg.norm(p_cam.reshape(3))))
        )
        if view_cos <= float(view_cos_min):
            continue
        uv = project_points(p_cam.reshape(1, 3), K)[0]
        if not (-64.0 <= float(uv[0]) < float(width_px) + 64.0 and -64.0 <= float(uv[1]) < float(height_px) + 64.0):
            continue
        visible.append(dot)
        guide[str(dot.dot_id)] = (float(uv[0]), float(uv[1]))
    return visible, guide


def _predict_next_rotation(
    prev_rotations: Sequence[np.ndarray],
) -> Optional[np.ndarray]:
    """Predict the next rotation from the previous one or two estimates."""
    if len(prev_rotations) <= 0:
        return None
    if len(prev_rotations) == 1:
        return np.asarray(prev_rotations[-1], dtype=np.float64).copy()
    R_prev = np.asarray(prev_rotations[-1], dtype=np.float64)
    R_prev_prev = np.asarray(prev_rotations[-2], dtype=np.float64)
    return (R_prev @ R_prev_prev.T) @ R_prev


def _nearest_distance_signatures(points_uv: np.ndarray, k_neighbors: int = 4) -> np.ndarray:
    """Summarise local point spacing for geometry-based dot assignment."""
    pts = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] <= 0:
        return np.zeros((0, int(k_neighbors)), dtype=np.float64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    kk = max(1, min(int(k_neighbors), max(1, int(pts.shape[0]) - 1)))
    sig = np.sort(d, axis=1)[:, :kk]
    if kk < int(k_neighbors):
        pad_val = np.nanmedian(sig, axis=1, keepdims=True)
        pad = np.repeat(pad_val, int(k_neighbors) - kk, axis=1)
        sig = np.concatenate([sig, pad], axis=1)
    return sig.astype(np.float64)


def detect_dot_centers_geom_assign(
    frame_bgr: np.ndarray,
    dot_layout: Sequence[DotSpec],
    K: np.ndarray,
    circle: Tuple[float, float, float],
    R_pred: Optional[np.ndarray],
    t_cm: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    guide_radius_px: Optional[float] = None,
    color_weight: float = 0.12,
    neighbourhood_weight: float = 0.65,
    view_cos_min: float = 0.02,
) -> Dict[str, Tuple[float, float]]:
    """Assign detected blobs to known dot IDs using projected geometry and colour."""
    blobs = _detect_dot_blob_candidates(frame_bgr, roi_mask=roi_mask)
    if not blobs:
        return {}
    if R_pred is None:
        return detect_dot_centers_blob_assign(frame_bgr, dot_layout, roi_mask=roi_mask)

    height_px, width_px = frame_bgr.shape[:2]
    visible, guide = _project_visible_dot_guides(
        np.asarray(R_pred, dtype=np.float64),
        np.asarray(t_cm, dtype=np.float64).reshape(3, 1),
        dot_layout,
        K,
        width_px,
        height_px,
        view_cos_min=float(view_cos_min),
    )
    if len(visible) < 4:
        return detect_dot_centers_blob_assign(frame_bgr, dot_layout, roi_mask=roi_mask)

    pred_uv = np.array([guide[d.dot_id] for d in visible], dtype=np.float64)
    obs_uv = np.array([blob["uv"] for blob in blobs], dtype=np.float64)
    pred_sig = _nearest_distance_signatures(pred_uv, k_neighbors=4)
    obs_sig = _nearest_distance_signatures(obs_uv, k_neighbors=4)

    target_bgr = np.array([d.bgr for d in visible], dtype=np.uint8).reshape(-1, 1, 3)
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    blob_lab = np.array([blob["mean_lab"] for blob in blobs], dtype=np.float64)

    cx, cy, r = map(float, circle)
    pos_scale = float(guide_radius_px) if guide_radius_px is not None else max(18.0, 0.22 * float(r))
    pos_scale = max(8.0, float(pos_scale))

    cost_pos = np.linalg.norm(pred_uv[:, None, :] - obs_uv[None, :, :], axis=2) / pos_scale
    pred_scale = np.maximum(8.0, np.nanmedian(pred_sig, axis=1, keepdims=True))
    cost_sig = np.mean(np.abs(pred_sig[:, None, :] - obs_sig[None, :, :]) / pred_scale[:, None, :], axis=2)
    d_lab = blob_lab[None, :, 1:3] - target_lab[:, None, 1:3]
    cost_color = np.linalg.norm(d_lab, axis=2) / 80.0
    cost = cost_pos + float(neighbourhood_weight) * cost_sig + float(color_weight) * cost_color

    max_pos = max(1.4, 2.4 * pos_scale / max(1.0, pos_scale))
    cost[cost_pos > max_pos] = np.inf

    if _linear_sum_assignment is not None:
        gated = cost.copy()
        gated[~np.isfinite(gated)] = 1.0e6
        row_ind, col_ind = _linear_sum_assignment(gated)
        pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
    else:
        pairs = []
        flat = []
        for ri in range(cost.shape[0]):
            for ci in range(cost.shape[1]):
                val = float(cost[ri, ci])
                if math.isfinite(val):
                    flat.append((val, ri, ci))
        flat.sort(key=lambda item: item[0])
        used_r = set()
        used_c = set()
        for _val, ri, ci in flat:
            if ri in used_r or ci in used_c:
                continue
            used_r.add(ri)
            used_c.add(ci)
            pairs.append((ri, ci))

    centres: Dict[str, Tuple[float, float]] = {}
    for ri, ci in pairs:
        c_best = float(cost[ri, ci])
        if not math.isfinite(c_best):
            continue
        row_costs = cost[ri, :]
        finite = row_costs[np.isfinite(row_costs)]
        if finite.size >= 2:
            srt = np.sort(finite)
            second = float(srt[1])
            if not (c_best <= 0.85 * second or (second - c_best) >= 0.22):
                continue
        if float(cost_pos[ri, ci]) > 1.6:
            continue
        dot = visible[ri]
        u, v = obs_uv[ci]
        refined = refine_center_weighted_bgr(frame_bgr, tuple(map(int, dot.bgr)), (float(u), float(v)))
        centres[dot.dot_id] = refined if refined is not None else (float(u), float(v))
    return centres


def build_geom_assign_candidate_sets_patch(
    frame_patch: np.ndarray,
    dot_layout: Sequence[DotSpec],
    K: np.ndarray,
    circle_patch: Tuple[float, float, float],
    roi_patch: Optional[np.ndarray],
    R_pred: Optional[np.ndarray],
    t_patch_cm: np.ndarray,
    dot_tol: int,
    guide_radius_px: float,
    view_cos_min: float = 0.02,
) -> List[Tuple[str, Dict[str, Tuple[float, float]]]]:
    """Build fallback candidate dot assignments for a cropped ball patch."""
    cand_sets_patch: List[Tuple[str, Dict[str, Tuple[float, float]]]] = []
    if R_pred is None:
        dots_patch_bgr = detect_dot_centers_bgr(
            frame_patch,
            dot_layout,
            tol=int(dot_tol),
            roi_mask=roi_patch,
            guide_centres=None,
            guide_radius_px=None,
        )
        if len(dots_patch_bgr) >= 4:
            cand_sets_patch.append(("bgr_patch", dots_patch_bgr))
        dots_patch_blob = detect_dot_centers_blob_assign(
            frame_patch,
            dot_layout,
            roi_mask=roi_patch,
            guide_centres=None,
            guide_radius_px=None,
        )
        if len(dots_patch_blob) >= 4:
            cand_sets_patch.append(("blob_patch", dots_patch_blob))
    else:
        dots_patch_geom = detect_dot_centers_geom_assign(
            frame_patch,
            dot_layout,
            K,
            circle_patch,
            R_pred,
            np.asarray(t_patch_cm, dtype=np.float64).reshape(3, 1),
            roi_mask=roi_patch,
            guide_radius_px=float(guide_radius_px),
            view_cos_min=float(view_cos_min),
        )
        if len(dots_patch_geom) >= 4:
            cand_sets_patch.append(("geom_patch", dots_patch_geom))
        _visible, guide_patch = _project_visible_dot_guides(
            np.asarray(R_pred, dtype=np.float64),
            np.asarray(t_patch_cm, dtype=np.float64).reshape(3, 1),
            dot_layout,
            K,
            int(frame_patch.shape[1]),
            int(frame_patch.shape[0]),
            view_cos_min=float(view_cos_min),
        )
        if guide_patch:
            dots_patch_bgr_guided = detect_dot_centers_bgr(
                frame_patch,
                dot_layout,
                tol=int(dot_tol),
                roi_mask=roi_patch,
                guide_centres=guide_patch,
                guide_radius_px=float(guide_radius_px),
            )
            if len(dots_patch_bgr_guided) >= 4:
                cand_sets_patch.append(("bgr_guided_patch", dots_patch_bgr_guided))
        dots_patch_blob = detect_dot_centers_blob_assign(
            frame_patch,
            dot_layout,
            roi_mask=roi_patch,
            guide_centres=None,
            guide_radius_px=None,
        )
        if len(dots_patch_blob) >= 4:
            cand_sets_patch.append(("blob_patch", dots_patch_blob))
    if not cand_sets_patch:
        dots_patch = detect_dot_centers_blob_assign(
            frame_patch,
            dot_layout,
            roi_mask=roi_patch,
            guide_centres=None,
            guide_radius_px=None,
        )
        cand_sets_patch = [("blob_patch_fallback", dots_patch)]
    return cand_sets_patch


def candidate_pose_score(
    reproj_rms_px: float,
    R_cb: np.ndarray,
    R_pred: Optional[np.ndarray] = None,
    continuity_weight: float = 2.0,
    free_angle_deg: float = 8.0,
) -> float:
    """Score a candidate PnP pose using reprojection error and pose continuity."""
    score = float(reproj_rms_px)
    if R_pred is None:
        return score
    dR = np.asarray(R_cb, dtype=np.float64) @ np.asarray(R_pred, dtype=np.float64).T
    rv, _ = cv2.Rodrigues(dR)
    angle = float(np.linalg.norm(rv))
    free_angle_rad = math.radians(max(0.0, float(free_angle_deg)))
    excess = max(0.0, angle - free_angle_rad)
    return score + float(continuity_weight) * excess


def detect_dot_centers_blob_assign(
    frame_bgr: np.ndarray,
    dot_layout: Sequence[DotSpec],
    roi_mask: Optional[np.ndarray] = None,
    guide_centres: Optional[Dict[str, Tuple[float, float]]] = None,
    guide_radius_px: Optional[float] = None,
) -> Dict[str, Tuple[float, float]]:
    """Detect dot blobs (color-agnostic) then assign each blob to at most one dot ID (color-based).

    This avoids the common failure mode of per-ID thresholding on real/phone footage where a single physical dot
    matches multiple colour thresholds, producing duplicate IDs and breaking PnP.

    Note: This is still colour-based identification (we need known 2D↔3D correspondences for PnP), but the
    segmentation step is independent of the dot layout colours.
    """
    h, w = frame_bgr.shape[:2]
    if roi_mask is None:
        roi = np.full((h, w), 255, dtype=np.uint8)
    else:
        roi = roi_mask.astype(np.uint8)

    # Segment "not ball surface" regions in Lab a/b space (robust to global tints and shading on the ball).
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    mean_l, mean_a, mean_b, _ = cv2.mean(lab, mask=roi)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)
    d = np.sqrt((a - float(mean_a)) ** 2 + (b - float(mean_b)) ** 2).astype(np.float32)

    d_roi = d[roi > 0].reshape(-1)
    if d_roi.size == 0:
        return {}
    # Use a small stride-sample for robust quantiles (fast on 4K phone frames).
    stride = max(1, int(d_roi.size // 50_000))
    samp = d_roi[::stride]
    q95, q99 = np.percentile(samp, [95.0, 99.0])
    thr = float(q95 + 0.35 * (q99 - q95))
    thr = float(np.clip(thr, 18.0, 80.0))

    mask = (d > thr).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, mask, mask=roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return {}

    # Candidate blobs.
    blobs = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw <= 2 or bh <= 2:
            continue
        aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        if aspect > 2.8:
            continue
        fill = float(area) / float(bw * bh)
        if fill < 0.18:
            continue
        cx, cy = centroids[idx]
        if not (math.isfinite(float(cx)) and math.isfinite(float(cy))):
            continue
        blobs.append((idx, float(cx), float(cy), x, y, bw, bh, area))

    if not blobs:
        return {}

    # Precompute target colours in Lab for assignment cost (use a/b strongly, L weakly).
    target_bgr = np.array([d.bgr for d in dot_layout], dtype=np.uint8).reshape(-1, 1, 3)
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    target_ids = [d.dot_id for d in dot_layout]

    guide_r = float(guide_radius_px) if guide_radius_px is not None else 0.0
    guide_xy = None
    if guide_centres is not None and guide_r > 1.0:
        guide_xy = []
        for dot_id in target_ids:
            if dot_id in guide_centres:
                u, v = guide_centres[dot_id]
                guide_xy.append((float(u), float(v)))
            else:
                guide_xy.append((float("nan"), float("nan")))
        guide_xy = np.array(guide_xy, dtype=np.float32)

    # Blob representative colours (mean BGR inside eroded blob mask) and centroids.
    blob_uv = np.zeros((len(blobs), 2), dtype=np.float32)
    blob_lab = np.zeros((len(blobs), 3), dtype=np.float32)
    for i, (idx, cx, cy, x, y, bw, bh, _area) in enumerate(blobs):
        blob_uv[i, :] = (float(cx), float(cy))
        lab_roi = lab[y : y + bh, x : x + bw]
        lbl = labels[y : y + bh, x : x + bw]
        m = (lbl == idx).astype(np.uint8) * 255
        m_er = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
        if int(cv2.countNonZero(m_er)) < 30:
            m_er = m
        mean_l2, mean_a2, mean_b2, _ = cv2.mean(lab_roi, mask=m_er)
        blob_lab[i, :] = (float(mean_l2), float(mean_a2), float(mean_b2))

    # Cost matrix: colour distance (+ optional guide distance penalty).
    d_ab = blob_lab[:, None, 1:3] - target_lab[None, :, 1:3]
    cost = np.linalg.norm(d_ab, axis=2)
    cost = cost + 0.15 * np.abs(blob_lab[:, None, 0] - target_lab[None, :, 0])

    if guide_xy is not None:
        du = blob_uv[:, None, 0] - guide_xy[None, :, 0]
        dv = blob_uv[:, None, 1] - guide_xy[None, :, 1]
        dist = np.sqrt(du * du + dv * dv)
        has_g = np.isfinite(guide_xy[None, :, 0]) & np.isfinite(guide_xy[None, :, 1])
        # Penalty scaled so that a ~guide radius mismatch is comparable to a big colour error.
        cost = cost + np.where(has_g, (28.0 * dist / max(1e-6, guide_r)), 0.0)
        # Hard gate far-away blobs for guided IDs.
        cost = np.where(has_g & (dist > (1.35 * guide_r)), np.inf, cost)

    # Greedy one-to-one assignment (blob -> dot ID) by lowest cost.
    pairs = []
    for bi in range(cost.shape[0]):
        for di in range(cost.shape[1]):
            c = float(cost[bi, di])
            if math.isfinite(c):
                pairs.append((c, bi, di))
    pairs.sort(key=lambda t: t[0])

    assigned_blobs = set()
    assigned_dots = set()
    centres: Dict[str, Tuple[float, float]] = {}
    for c, bi, di in pairs:
        if bi in assigned_blobs or di in assigned_dots:
            continue
        # Ignore extremely ambiguous matches (keeps PnP stable on hard frames).
        if c > 120.0:
            continue
        assigned_blobs.add(bi)
        assigned_dots.add(di)
        dot_id = target_ids[di]
        u, v = blob_uv[bi, 0], blob_uv[bi, 1]
        refined = refine_center_weighted_bgr(frame_bgr, tuple(map(int, dot_layout[di].bgr)), (float(u), float(v)))
        centres[dot_id] = refined if refined is not None else (float(u), float(v))
    return centres


def solve_pnp_from_dots(
    img_points_by_id: Dict[str, Tuple[float, float]],
    dot_layout: Sequence[DotSpec],
    K: np.ndarray,
    dist: np.ndarray,
    prev_rvec: Optional[np.ndarray] = None,
    prev_tvec: Optional[np.ndarray] = None,
    use_ransac: bool = False,
    max_pred_err_px: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Estimate ball pose from known 3D dot coordinates and measured 2D centroids."""
    id_to_dot = {d.dot_id: d for d in dot_layout}
    common = [dot_id for dot_id in img_points_by_id.keys() if dot_id in id_to_dot]
    if len(common) < 4:
        return None
    common = sorted(common)

    obj_points = np.array([id_to_dot[i].pos_cm for i in common], dtype=np.float64).reshape(-1, 3)
    img_points = np.array([img_points_by_id[i] for i in common], dtype=np.float64).reshape(-1, 1, 2)

    have_guess = prev_rvec is not None and prev_tvec is not None

    # Optional gating: when we have a previous pose, reject dot detections that are far from the predicted location.
    # This is especially helpful on phone/real video where colour-based dot IDs can occasionally misassociate.
    if have_guess and max_pred_err_px is not None and float(max_pred_err_px) > 0.0 and obj_points.shape[0] >= 6:
        try:
            R_prev, _ = cv2.Rodrigues(prev_rvec)
            t_prev = prev_tvec.reshape(3).astype(np.float64)
            pts_cam = (R_prev @ obj_points.T).T + t_prev.reshape(1, 3)
            uv_pred = project_points(pts_cam, K)
            uv_obs = img_points.reshape(-1, 2)
            d = np.linalg.norm(uv_pred - uv_obs, axis=1)
            keep = d <= float(max_pred_err_px)
            if int(np.sum(keep)) >= 4:
                obj_points = obj_points[keep, :]
                img_points = img_points[keep, :, :]
        except Exception:
            pass

    # Robust solve when we have enough points: reject outlier dot centroids (often caused by partial
    # occlusion near the rim) before refining.
    if bool(use_ransac) and obj_points.shape[0] >= 6:
        try:
            cv2.setRNGSeed(1)
        except Exception:
            pass
        if have_guess:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_points,
                img_points,
                K,
                dist,
                rvec=prev_rvec.copy(),
                tvec=prev_tvec.copy(),
                useExtrinsicGuess=True,
                iterationsCount=80,
                reprojectionError=3.0,
                confidence=0.999,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_points,
                img_points,
                K,
                dist,
                iterationsCount=80,
                reprojectionError=3.0,
                confidence=0.999,
                flags=cv2.SOLVEPNP_SQPNP,
            )
        if ok and inliers is not None and int(inliers.size) >= 4:
            idx = inliers.reshape(-1).astype(int)
            obj_in = obj_points[idx, :]
            img_in = img_points[idx, :, :]
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj_in, img_in, K, dist, rvec, tvec)
            except Exception:
                pass
            R, _ = cv2.Rodrigues(rvec)
            return rvec, tvec, R

    if have_guess:
        ok, rvec, tvec = cv2.solvePnP(
            obj_points,
            img_points,
            K,
            dist,
            rvec=prev_rvec.copy(),
            tvec=prev_tvec.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, K, dist, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_points, img_points, K, dist, rvec, tvec)
        except Exception:
            pass
        R, _ = cv2.Rodrigues(rvec)
        return rvec, tvec, R

    # No prior: SQPNP is stable for small point counts; refine with LM.
    ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, K, dist, flags=cv2.SOLVEPNP_AP3P)
        if not ok:
            return None
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj_points, img_points, K, dist, rvec, tvec)
    except Exception:
        pass
    R, _ = cv2.Rodrigues(rvec)
    return rvec, tvec, R


def solve_pnp_from_dots_pruned(
    img_points_by_id: Dict[str, Tuple[float, float]],
    dot_layout: Sequence[DotSpec],
    K: np.ndarray,
    dist: np.ndarray,
    prev_rvec: Optional[np.ndarray] = None,
    prev_tvec: Optional[np.ndarray] = None,
    use_ransac: bool = False,
    max_pred_err_px: Optional[float] = None,
    prune_reproj_px: float = 2.8,
    max_prune_iters: int = 3,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Tuple[float, float]], float]]:
    """Run PnP and iteratively remove the worst reprojection outlier."""
    dots_use = {str(k): (float(v[0]), float(v[1])) for k, v in img_points_by_id.items()}
    solved = solve_pnp_from_dots(
        dots_use,
        dot_layout,
        K,
        dist,
        prev_rvec=prev_rvec,
        prev_tvec=prev_tvec,
        use_ransac=bool(use_ransac),
        max_pred_err_px=max_pred_err_px,
    )
    if solved is None:
        return None

    id_to_dot = {d.dot_id: d for d in dot_layout}
    prune_thr = max(0.8, float(prune_reproj_px))
    rvec, tvec, R = solved
    kept = dots_use
    reproj_rms = float("nan")
    for _ in range(max(0, int(max_prune_iters)) + 1):
        ids = [dot_id for dot_id in kept.keys() if dot_id in id_to_dot]
        if len(ids) < 4:
            break
        obj = np.array([id_to_dot[dot_id].pos_cm for dot_id in ids], dtype=np.float64).reshape(-1, 3)
        img = np.array([kept[dot_id] for dot_id in ids], dtype=np.float64).reshape(-1, 2)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        uv = proj.reshape(-1, 2).astype(np.float64)
        err = np.linalg.norm(uv - img, axis=1)
        reproj_rms = float(np.sqrt(np.mean(err * err)))
        worst_idx = int(np.argmax(err))
        if not math.isfinite(float(err[worst_idx])) or float(err[worst_idx]) <= prune_thr or len(ids) <= 4:
            break
        worst_id = ids[worst_idx]
        kept = {dot_id: uv_pt for dot_id, uv_pt in kept.items() if dot_id != worst_id}
        solved_next = solve_pnp_from_dots(
            kept,
            dot_layout,
            K,
            dist,
            prev_rvec=rvec,
            prev_tvec=tvec,
            use_ransac=bool(use_ransac),
            max_pred_err_px=max_pred_err_px,
        )
        if solved_next is None:
            break
        rvec, tvec, R = solved_next
    return rvec, tvec, R, kept, float(reproj_rms)


def estimate_rotation_orthographic(
    circle: Tuple[float, float, float],
    img_points_by_id: Dict[str, Tuple[float, float]],
    dot_layout: Sequence[DotSpec],
    ball_radius_cm: float,
) -> Optional[np.ndarray]:
    """Legacy orthographic pose estimate retained for comparison only."""
    cx, cy, r_px = float(circle[0]), float(circle[1]), float(circle[2])
    if r_px <= 1e-6:
        return None
    px_to_cm = float(ball_radius_cm) / float(r_px)
    id_to_dot = {d.dot_id: d for d in dot_layout}

    common = [dot_id for dot_id in img_points_by_id.keys() if dot_id in id_to_dot]
    if len(common) < 3:
        return None

    A = np.array([id_to_dot[i].pos_cm for i in common], dtype=np.float64)  # ball frame
    B = []
    R_cm = float(ball_radius_cm)
    for i in common:
        u, v = img_points_by_id[i]
        x = (float(u) - cx) * px_to_cm
        y = (float(v) - cy) * px_to_cm
        rr2 = x * x + y * y
        if rr2 > R_cm * R_cm:
            # Numerical / detection noise near rim; clamp.
            scale = (R_cm - 1e-6) / math.sqrt(max(1e-12, rr2))
            x *= scale
            y *= scale
            rr2 = x * x + y * y
        z = -math.sqrt(max(0.0, (R_cm * R_cm) - rr2))  # visible hemisphere faces camera
        B.append((x, y, z))
    B = np.array(B, dtype=np.float64)  # camera frame (relative to center)
    return _kabsch_rotation(A, B)


def translation_from_circle(
    cam: CameraSpec,
    ball_radius_cm: float,
    circle: Tuple[float, float, float],
) -> Optional[np.ndarray]:
    """Estimate sphere centre translation (camera frame) from detected image circle + known radius.

    Uses exact perspective relationship for a sphere silhouette:
      r_px = f * R / sqrt(d^2 - R^2), where d = ||t||.
    With measured image centre (u,v), solve for t = [X,Y,Z].
    """
    u_c, v_c, r_px = float(circle[0]), float(circle[1]), float(circle[2])
    if r_px <= 1e-6:
        return None
    f = float(cam.focal_px)
    R = float(ball_radius_cm)
    dx = u_c - float(cam.principal_cx)
    dy = v_c - float(cam.principal_cy)

    d = R * math.sqrt(1.0 + (f * f) / (r_px * r_px))
    denom = math.sqrt(1.0 + (dx * dx + dy * dy) / (f * f))
    Z = d / max(1e-12, denom)
    X = dx * Z / f
    Y = dy * Z / f
    return np.array([[X], [Y], [Z]], dtype=np.float64)


def ray_sphere_intersection(
    cam: CameraSpec,
    t_cm: np.ndarray,
    ball_radius_cm: float,
    uv_px: Tuple[float, float],
) -> Optional[np.ndarray]:
    """Intersect camera ray through pixel with sphere. Returns 3D point in camera frame."""
    u, v = float(uv_px[0]), float(uv_px[1])
    f = float(cam.focal_px)
    x_n = (u - float(cam.principal_cx)) / f
    y_n = (v - float(cam.principal_cy)) / f
    ray = np.array([x_n, y_n, 1.0], dtype=np.float64)

    t = t_cm.reshape(3).astype(np.float64)
    R = float(ball_radius_cm)
    a = float(np.dot(ray, ray))
    rt = float(np.dot(ray, t))
    c = float(np.dot(t, t) - R * R)
    disc = rt * rt - a * c
    if disc < 0.0:
        return None
    s = math.sqrt(max(0.0, disc))

    lam = (rt - s) / max(1e-12, a)
    if lam <= 0.0:
        lam = (rt + s) / max(1e-12, a)
    if lam <= 0.0:
        return None
    return lam * ray


def estimate_pose_sphere_lift(
    cam: CameraSpec,
    circle: Tuple[float, float, float],
    img_points_by_id: Dict[str, Tuple[float, float]],
    dot_layout: Sequence[DotSpec],
    ball_radius_cm: float,
    min_view_cos: float = 0.12,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """2D->3D 'sphere-lift' pose:
    1) estimate translation t from the detected sphere circle,
    2) intersect pixel rays with the sphere to recover 3D dot points in camera frame,
    3) Kabsch-fit rotation aligning known dot points (ball frame) to recovered camera points.
    """
    t_cm = translation_from_circle(cam, ball_radius_cm=ball_radius_cm, circle=circle)
    if t_cm is None:
        return None

    id_to_dot = {d.dot_id: d for d in dot_layout}
    common = [dot_id for dot_id in img_points_by_id.keys() if dot_id in id_to_dot]
    if len(common) < 3:
        return None

    A = []
    B = []
    for dot_id in common:
        P = ray_sphere_intersection(cam, t_cm=t_cm, ball_radius_cm=ball_radius_cm, uv_px=img_points_by_id[dot_id])
        if P is None:
            continue
        p_rel = P - t_cm.reshape(3)
        # Filter dots close to the horizon (blob centroids are biased there).
        view_cos = float(np.dot(p_rel, -P) / (max(1e-12, np.linalg.norm(p_rel)) * max(1e-12, np.linalg.norm(P))))
        if view_cos < float(min_view_cos):
            continue
        A.append(id_to_dot[dot_id].pos_cm)
        B.append((float(p_rel[0]), float(p_rel[1]), float(p_rel[2])))

    if len(A) < 3:
        return None

    A_np = np.array(A, dtype=np.float64)
    B_np = np.array(B, dtype=np.float64)
    R_cb = _kabsch_rotation(A_np, B_np)
    return R_cb, t_cm

def omega_from_rotations(
    rotations: Sequence[np.ndarray],
    fps: float,
    baseline_frames: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (axis[M,3], omega_rad_s[M], omega_vec[M,3]) from rotations over a time baseline.

    If baseline_frames=1, this matches the classic frame-to-frame estimate using consecutive rotations.
    Larger baselines reduce noise amplification from numerical differentiation by measuring rotation over a
    longer interval, without requiring knowledge of the true spin rate.
    """
    b = int(baseline_frames)
    if b < 1:
        raise ValueError("baseline_frames must be >= 1.")
    if len(rotations) < (b + 1):
        raise ValueError("Need at least baseline_frames+1 rotations.")
    axes = []
    omegas = []
    omega_vecs = []
    prev_axis = None
    for i in range(b, len(rotations)):
        R = rotations[i]
        Rp = rotations[i - b]
        R_rel = R @ Rp.T
        rvec_rel, _ = cv2.Rodrigues(R_rel)
        rv = rvec_rel.reshape(3)
        angle = float(np.linalg.norm(rv))
        if angle < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            omega = 0.0
        else:
            axis = rv / angle
            if prev_axis is not None and float(np.dot(axis, prev_axis)) < 0.0:
                axis = -axis
                angle = -angle
            omega = angle * float(fps) / float(b)
            prev_axis = axis
        axes.append(axis.astype(np.float64))
        omegas.append(float(omega))
        omega_vecs.append((axis * float(omega)).astype(np.float64))
    return np.stack(axes, axis=0), np.array(omegas, dtype=np.float64), np.stack(omega_vecs, axis=0)


def _angle_between_unit(a: np.ndarray, b: np.ndarray) -> float:
    """Return unsigned angular difference between two axes in radians."""
    a = _unit(a)
    b = _unit(b)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(math.acos(abs(d)))  # sign ambiguity


def plot_series(
    out_path: Path,
    t: np.ndarray,
    y_true: float | np.ndarray,
    y_est: np.ndarray,
    title: str,
    ylabel: str,
):
    """Save a true-vs-estimated scalar time-series plot."""
    plt.figure(figsize=(10, 4))
    plt.plot(t, y_est, label="estimated", linewidth=1.8)
    if np.isscalar(y_true):
        plt.axhline(float(y_true), color="k", linestyle="--", linewidth=1.2, label="true")
    else:
        y = np.asarray(y_true, dtype=np.float64).reshape(-1)
        if y.size == 1:
            plt.axhline(float(y[0]), color="k", linestyle="--", linewidth=1.2, label="true")
        else:
            if y.shape[0] != t.shape[0]:
                raise ValueError(f"plot_series: y_true length {y.shape[0]} != t length {t.shape[0]}")
            plt.plot(t, y, color="k", linestyle="--", linewidth=1.2, label="true")
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=200)
    plt.close()


def moving_average_valid(x: np.ndarray, window: int) -> np.ndarray:
    """Compute a moving average using only fully populated windows."""
    w = int(window)
    if w <= 1:
        return x.copy()
    if x.ndim == 1:
        if x.size < w:
            return np.array([], dtype=np.float64)
        ker = np.ones(w, dtype=np.float64) / float(w)
        return np.convolve(x.astype(np.float64), ker, mode="valid")
    if x.ndim == 2:
        if x.shape[0] < w:
            return np.zeros((0, x.shape[1]), dtype=np.float64)
        out = []
        for i in range(x.shape[1]):
            out.append(moving_average_valid(x[:, i], w))
        return np.stack(out, axis=1)
    raise ValueError("moving_average_valid supports 1D or 2D arrays.")


def _mad_std(x: np.ndarray) -> float:
    """Robust standard deviation estimate via MAD (median absolute deviation)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size < 2:
        return 0.0
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    return float(mad / 0.6744897501960817)  # Phi^-1(0.75)


def _estimate_rw_qr(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate random-walk process/measurement variances from a 1D series.

    Model: x_k = x_{k-1} + w_k,  w~N(0,Q);  z_k = x_k + v_k, v~N(0,R)

    Using differences:
      d_k  = z_k - z_{k-1}                => var(d)  = Q + 2R
      dd_k = z_k - 2 z_{k-1} + z_{k-2}    => var(dd) = 2Q + 6R

    Solve:
      R = (var(dd) - 2 var(d)) / 2
      Q = var(d) - 2R
    """
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if z.size < 5:
        # Fallback: small, stable values.
        return np.array([1e-6], dtype=np.float64), np.array([1e-4], dtype=np.float64)
    d = np.diff(z)
    dd = z[2:] - 2.0 * z[1:-1] + z[:-2]
    var_d = float(_mad_std(d) ** 2)
    var_dd = float(_mad_std(dd) ** 2)
    R = 0.5 * (var_dd - 2.0 * var_d)
    Q = var_d - 2.0 * R
    R = float(max(1e-12, R))
    Q = float(max(1e-12, Q))
    return np.array([Q], dtype=np.float64), np.array([R], dtype=np.float64)


def kalman_filter_random_walk(z: np.ndarray, gate_sigma: float = 6.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Random-walk Kalman filter for a 1D series (scalar)."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return z.copy(), {"Q": float("nan"), "R": float("nan"), "gated_pct": float("nan")}
    Q_arr, R_arr = _estimate_rw_qr(z)
    Q = float(Q_arr[0])
    R = float(R_arr[0])
    x = float(z[0])
    P = float(R)
    out = np.zeros_like(z, dtype=np.float64)
    out[0] = x
    gated = 0
    for k in range(1, z.size):
        # Predict
        Pp = P + Q
        xp = x
        # Update with robust (clipped) innovations.
        S = Pp + R
        innov = float(z[k] - xp)
        if gate_sigma > 0.0:
            limit = float(gate_sigma) * math.sqrt(max(1e-18, S))
            if abs(innov) > limit:
                innov = math.copysign(limit, innov)
                gated += 1
        K = Pp / max(1e-18, S)
        x = xp + K * innov
        P = (1.0 - K) * Pp
        out[k] = x
    gated_pct = 100.0 * float(gated) / max(1.0, float(z.size - 1))
    return out, {"Q": float(Q), "R": float(R), "gated_pct": float(gated_pct)}


def kalman_filter_random_walk_vec(z: np.ndarray, gate_sigma: float = 6.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Component-wise random-walk Kalman filter for (N,3) omega vectors."""
    z = np.asarray(z, dtype=np.float64)
    if z.size == 0:
        return z.copy(), {"Q": float("nan"), "R": float("nan"), "gated_pct": float("nan")}
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError("kalman_filter_random_walk_vec expects shape (N,3).")
    out = np.zeros_like(z, dtype=np.float64)
    qs = []
    rs = []
    gps = []
    for j in range(3):
        col, info = kalman_filter_random_walk(z[:, j], gate_sigma=float(gate_sigma))
        out[:, j] = col
        qs.append(float(info["Q"]))
        rs.append(float(info["R"]))
        gps.append(float(info["gated_pct"]))
    return out, {"Q": float(np.mean(qs)), "R": float(np.mean(rs)), "gated_pct": float(np.mean(gps))}


def _prepend_first_sample(x: np.ndarray, target_len: Optional[int] = None) -> np.ndarray:
    """Make a frame-to-frame series full-length by repeating the first valid sample at t=0."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        if target_len is None:
            return x.copy()
        if x.ndim == 1:
            return np.zeros((int(target_len),), dtype=np.float64)
        if x.ndim == 2:
            return np.zeros((int(target_len), x.shape[1]), dtype=np.float64)
        raise ValueError("_prepend_first_sample supports 1D or 2D arrays.")
    if x.ndim == 1:
        out = np.concatenate([x[:1], x], axis=0)
    elif x.ndim == 2:
        out = np.concatenate([x[:1, :], x], axis=0)
    else:
        raise ValueError("_prepend_first_sample supports 1D or 2D arrays.")
    if target_len is None:
        return out
    n = int(target_len)
    if out.shape[0] >= n:
        return out[:n].copy()
    if out.ndim == 1:
        pad = np.repeat(out[-1:], n - out.shape[0], axis=0)
    else:
        pad = np.repeat(out[-1:, :], n - out.shape[0], axis=0)
    return np.concatenate([out, pad], axis=0)


def _axis_from_omega_vec(omega_vec: np.ndarray) -> np.ndarray:
    """Convert angular-velocity vectors into unit spin axes."""
    z = np.asarray(omega_vec, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float64)
    mags = np.linalg.norm(z, axis=1)
    out = np.zeros_like(z)
    valid = mags > 1e-12
    out[valid] = z[valid] / mags[valid, None]
    return out


def _rpm_from_omega_mag(omega_mag: np.ndarray) -> np.ndarray:
    """Convert angular-speed magnitude from rad/s to RPM."""
    return np.asarray(omega_mag, dtype=np.float64) * 60.0 / (2.0 * math.pi)


def _estimate_omega_framewise(rotations_cb: Sequence[np.ndarray], fps: float) -> np.ndarray:
    """Estimate angular velocity from consecutive relative rotations."""
    rot = np.asarray(rotations_cb, dtype=np.float64)
    n = int(rot.shape[0])
    omega = np.zeros((n, 3), dtype=np.float64)
    if n <= 1:
        return omega
    dt = 1.0 / max(1.0, float(fps))
    sign_ref: Optional[np.ndarray] = None
    for k in range(1, n):
        dR = rot[k] @ rot[k - 1].T
        rv, _ = cv2.Rodrigues(dR)
        rv3 = rv.reshape(3) / dt
        if sign_ref is None and float(np.linalg.norm(rv3)) > 1.0e-9:
            sign_ref = rv3.copy()
        elif sign_ref is not None and float(np.dot(rv3, sign_ref)) < 0.0:
            rv3 = -rv3
        if float(np.linalg.norm(rv3)) > 1.0e-9:
            sign_ref = rv3.copy()
        omega[k] = rv3
    omega[0] = omega[1]
    return omega


def _estimate_omega_causal_local_ls(
    rotations_cb: Sequence[np.ndarray],
    fps: float,
    target_cumulative_deg: float = 12.0,
    min_history: int = 1,
    max_history: int = 12,
    huber_delta_rad: float = 0.05,
) -> np.ndarray:
    """Estimate angular velocity with a causal local least-squares baseline."""
    rot = np.asarray(rotations_cb, dtype=np.float64)
    n = int(rot.shape[0])
    omega = np.full((n, 3), np.nan, dtype=np.float64)
    if n <= 1:
        return np.zeros((n, 3), dtype=np.float64)
    dt = 1.0 / max(1.0, float(fps))
    target_cumulative_rad = math.radians(max(1.0, float(target_cumulative_deg)))
    min_hist = max(1, int(min_history))
    max_hist = max(min_hist, int(max_history))
    prev_mag = 0.0
    for k in range(1, n):
        if prev_mag > 1.0e-9:
            frames_for_target = int(round(target_cumulative_rad / max(prev_mag * dt, 1.0e-9)))
        else:
            frames_for_target = min_hist
        hist = int(np.clip(frames_for_target, min_hist, min(max_hist, k)))
        i0 = max(0, int(k) - hist)
        rel_rows: List[np.ndarray] = []
        rel_dt: List[float] = []
        sign_ref: Optional[np.ndarray] = None
        for j in range(int(i0), int(k)):
            dR = rot[j] @ rot[k].T
            rv, _ = cv2.Rodrigues(dR)
            rv3 = rv.reshape(3)
            if sign_ref is None and float(np.linalg.norm(rv3)) > 1.0e-9:
                sign_ref = rv3.copy()
            elif sign_ref is not None and float(np.dot(rv3, sign_ref)) < 0.0:
                rv3 = -rv3
            rel_rows.append(rv3)
            rel_dt.append((float(j) - float(k)) * dt)
        if len(rel_rows) < 1:
            continue
        rel = np.asarray(rel_rows, dtype=np.float64)
        tau = np.asarray(rel_dt, dtype=np.float64).reshape(-1, 1)
        w = np.ones((int(rel.shape[0]), 1), dtype=np.float64)
        if len(rel_rows) == 1:
            denom_single = float(tau[0, 0])
            if abs(denom_single) > 1.0e-12:
                omega[k] = rel[0] / denom_single
                prev_mag = float(np.linalg.norm(omega[k]))
            continue
        for _ in range(4):
            denom = float(np.sum(w[:, 0] * (tau[:, 0] ** 2)))
            if denom <= 1.0e-12:
                break
            omega_k = np.sum(w * tau * rel, axis=0) / denom
            resid = rel - tau * omega_k.reshape(1, 3)
            resid_norm = np.linalg.norm(resid, axis=1)
            w[:, 0] = np.where(
                resid_norm <= float(huber_delta_rad),
                1.0,
                float(huber_delta_rad) / np.maximum(1.0e-9, resid_norm),
            )
        denom = float(np.sum(w[:, 0] * (tau[:, 0] ** 2)))
        if denom > 1.0e-12:
            omega[k] = np.sum(w * tau * rel, axis=0) / denom
            prev_mag = float(np.linalg.norm(omega[k]))
    finite = np.where(np.all(np.isfinite(omega), axis=1))[0]
    if finite.size == 0:
        return np.zeros((n, 3), dtype=np.float64)
    first = int(finite[0])
    omega[:first] = omega[first]
    for k in range(first + 1, n):
        if not np.all(np.isfinite(omega[k])):
            omega[k] = omega[k - 1]
    return omega


def _omega_measurement_sigma(omega_vec: np.ndarray) -> np.ndarray:
    """Estimate angular-velocity measurement noise per component."""
    z = np.asarray(omega_vec, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3 or z.shape[0] < 3:
        return np.full((3,), 0.25, dtype=np.float64)
    dd = z[2:, :] - 2.0 * z[1:-1, :] + z[:-2, :]
    sig = []
    for j in range(3):
        sigma_j = _mad_std(dd[:, j]) / math.sqrt(6.0)
        sig.append(float(max(1.0e-3, sigma_j)))
    return np.asarray(sig, dtype=np.float64)


def _filter_omega_vec_alpha_beta(
    omega_vec_meas: np.ndarray,
    fps: float,
    alpha: float = 0.5,
    beta: float = 0.04,
    gate_sigma: float = 6.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Smooth angular-velocity vectors with an alpha-beta filter and gating."""
    z = np.asarray(omega_vec_meas, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float64), {
            "alpha": float(alpha),
            "beta": float(beta),
            "gate_sigma": float(gate_sigma),
            "gated_pct": float("nan"),
        }
    dt = 1.0 / max(1.0, float(fps))
    alpha_f = float(np.clip(alpha, 0.0, 1.0))
    beta_f = float(max(0.0, beta))
    sigma = _omega_measurement_sigma(z)
    x = np.zeros_like(z, dtype=np.float64)
    v = np.zeros_like(z, dtype=np.float64)
    x[0] = z[0]
    if z.shape[0] >= 2:
        v[0] = (z[1] - z[0]) / dt
    gated = 0
    total = 0
    for k in range(1, z.shape[0]):
        xp = x[k - 1] + v[k - 1] * dt
        vp = v[k - 1]
        resid = z[k] - xp
        if gate_sigma > 0.0:
            limit = float(gate_sigma) * sigma
            clipped = np.clip(resid, -limit, limit)
            gated += int(np.count_nonzero(np.abs(resid) > limit))
            total += int(resid.size)
            resid = clipped
        x[k] = xp + alpha_f * resid
        v[k] = vp + (beta_f / dt) * resid
    gated_pct = 100.0 * float(gated) / max(1.0, float(total))
    return x, {
        "alpha": float(alpha_f),
        "beta": float(beta_f),
        "gate_sigma": float(gate_sigma),
        "gated_pct": float(gated_pct),
        "sigma_mean": float(np.mean(sigma)),
    }


def compute_spin_series_causal(rotations: Sequence[np.ndarray], fps: float) -> Dict[str, np.ndarray | Dict[str, float]]:
    """Return measured and smoothed spin-rate/axis series from pose rotations."""
    n = int(len(rotations))
    if n <= 0:
        return {
            "t_meas": np.zeros((0,), dtype=np.float64),
            "rpm_meas": np.zeros((0,), dtype=np.float64),
            "axis_meas": np.zeros((0, 3), dtype=np.float64),
            "omega_vec_meas": np.zeros((0, 3), dtype=np.float64),
            "t_est": np.zeros((0,), dtype=np.float64),
            "rpm_est": np.zeros((0,), dtype=np.float64),
            "axis_est": np.zeros((0, 3), dtype=np.float64),
            "omega_vec_est": np.zeros((0, 3), dtype=np.float64),
            "meta": {"filter_kind": "causal_vec_alpha_beta_hybrid", "input_kind": "empty"},
            "kf_info": {"alpha": float("nan"), "beta": float("nan"), "gated_pct": float("nan")},
        }
    fps_f = float(fps)
    t_meas = np.arange(n, dtype=np.float64) / fps_f
    if fps_f >= 60.0:
        omega_vec_meas = _estimate_omega_causal_local_ls(
            rotations,
            fps_f,
            target_cumulative_deg=24.0,
            min_history=1,
            max_history=24,
            huber_delta_rad=0.05,
        )
        omega_vec_axis_meas = _estimate_omega_framewise(rotations, fps_f)
        omega_vec_mag_est, kf_mag = _filter_omega_vec_alpha_beta(
            omega_vec_meas,
            fps_f,
            alpha=0.80,
            beta=0.08,
            gate_sigma=6.0,
        )
        omega_vec_axis_est, kf_axis = _filter_omega_vec_alpha_beta(
            omega_vec_axis_meas,
            fps_f,
            alpha=0.12,
            beta=0.01,
            gate_sigma=6.0,
        )
        rpm_meas = _rpm_from_omega_mag(np.linalg.norm(omega_vec_meas, axis=1))
        axis_meas = _axis_from_omega_vec(omega_vec_axis_meas)
        axis_est = _axis_from_omega_vec(omega_vec_axis_est)
        omega_mag_est = np.linalg.norm(omega_vec_mag_est, axis=1)
        omega_vec_est = axis_est * omega_mag_est[:, None]
        rpm_est = _rpm_from_omega_mag(omega_mag_est)
        spin_meta = {
            "filter_kind": "causal_vec_alpha_beta_hybrid",
            "input_kind": "local_ls_mag_framewise_axis",
            "history_frames_max": 24,
            "target_cumulative_deg": 24.0,
        }
        kf_info = {
            "alpha": float("nan"),
            "beta": float("nan"),
            "gated_pct": float(np.nanmean([kf_mag.get("gated_pct", float("nan")), kf_axis.get("gated_pct", float("nan"))])),
            "sigma_mean": float(np.nanmean([kf_mag.get("sigma_mean", float("nan")), kf_axis.get("sigma_mean", float("nan"))])),
            "alpha_mag": float(kf_mag.get("alpha", float("nan"))),
            "beta_mag": float(kf_mag.get("beta", float("nan"))),
            "alpha_axis": float(kf_axis.get("alpha", float("nan"))),
            "beta_axis": float(kf_axis.get("beta", float("nan"))),
            "gated_pct_mag": float(kf_mag.get("gated_pct", float("nan"))),
            "gated_pct_axis": float(kf_axis.get("gated_pct", float("nan"))),
            "sigma_mean_mag": float(kf_mag.get("sigma_mean", float("nan"))),
            "sigma_mean_axis": float(kf_axis.get("sigma_mean", float("nan"))),
        }
    else:
        omega_vec_meas = _estimate_omega_framewise(rotations, fps_f)
        rpm_meas = _rpm_from_omega_mag(np.linalg.norm(omega_vec_meas, axis=1))
        axis_meas = _axis_from_omega_vec(omega_vec_meas)
        omega_vec_est, kf_info = _filter_omega_vec_alpha_beta(
            omega_vec_meas,
            fps_f,
            alpha=0.80,
            beta=0.30,
            gate_sigma=6.0,
        )
        rpm_est = _rpm_from_omega_mag(np.linalg.norm(omega_vec_est, axis=1))
        axis_est = _axis_from_omega_vec(omega_vec_est)
        spin_meta = {
            "filter_kind": "causal_vec_alpha_beta_hybrid",
            "input_kind": "framewise",
            "history_frames_max": 1,
            "target_cumulative_deg": 0.0,
        }
    t_est = np.arange(n, dtype=np.float64) / fps_f
    return {
        "t_meas": t_meas,
        "rpm_meas": rpm_meas,
        "axis_meas": axis_meas,
        "omega_vec_meas": omega_vec_meas,
        "t_est": t_est,
        "rpm_est": rpm_est,
        "axis_est": axis_est,
        "omega_vec_est": omega_vec_est,
        "meta": spin_meta,
        "kf_info": kf_info,
    }


def _position_measurement_sigma(pos: np.ndarray) -> np.ndarray:
    """Estimate position measurement noise from second differences."""
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 3:
        return np.full((p.shape[1] if p.ndim == 2 else 1,), 1.0e-3, dtype=np.float64)
    dd = p[2:, :] - 2.0 * p[1:-1, :] + p[:-2, :]
    sig = []
    for j in range(p.shape[1]):
        sigma_j = _mad_std(dd[:, j]) / math.sqrt(6.0)
        sig.append(float(max(1.0e-6, sigma_j)))
    return np.asarray(sig, dtype=np.float64)


def compute_speed_series_causal(
    positions: np.ndarray,
    dt: float,
    init_samples: int = 4,
    gate_sigma: float = 6.0,
    reproj_rms_px: Optional[np.ndarray] = None,
    dot_counts: Optional[np.ndarray] = None,
    accel_sigma_scale: float = 0.18,
    quality_reproj_ref_px: float = 0.05,
    quality_reproj_pow: float = 4.0,
    quality_dot_pow: float = 2.0,
) -> Dict[str, np.ndarray | Dict[str, float]]:
    """Estimate position, velocity vector, and speed with a causal CV Kalman model."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] == 0:
        dim = pos.shape[1] if pos.ndim == 2 else 3
        return {
            "t": np.zeros((0,), dtype=np.float64),
            "position_est": np.zeros((0, dim), dtype=np.float64),
            "velocity_vec": np.zeros((0, dim), dtype=np.float64),
            "speed": np.zeros((0,), dtype=np.float64),
            "info": {"filter_kind": "causal_cv_kalman", "gated_pct": float("nan")},
        }
    n, dim = pos.shape
    dt_f = max(1.0e-12, float(dt))
    sigma_pos = _position_measurement_sigma(pos)
    if sigma_pos.shape[0] != dim:
        sigma_pos = np.full((dim,), float(np.nanmean(sigma_pos)) if sigma_pos.size else 1.0e-3, dtype=np.float64)
    accel_obs = np.zeros((max(0, n - 2), dim), dtype=np.float64)
    if n >= 3:
        accel_obs = (pos[2:, :] - 2.0 * pos[1:-1, :] + pos[:-2, :]) / (dt_f * dt_f)
    sigma_acc = []
    for j in range(dim):
        accel_sigma_j = _mad_std(accel_obs[:, j]) if accel_obs.size else 0.0
        accel_sigma_j = float(np.clip(accel_sigma_j * float(accel_sigma_scale), 1.0e-10, 0.5))
        sigma_acc.append(accel_sigma_j)
    sigma_acc = np.asarray(sigma_acc, dtype=np.float64)
    quality_scale = np.ones((n,), dtype=np.float64)
    if reproj_rms_px is not None:
        reproj_arr = np.asarray(reproj_rms_px, dtype=np.float64).reshape(-1)
        if reproj_arr.shape[0] != n:
            raise ValueError(f"reproj_rms_px length {reproj_arr.shape[0]} must equal positions length {n}.")
        dot_arr = np.asarray(dot_counts, dtype=np.float64).reshape(-1) if dot_counts is not None else np.full((n,), 10.0, dtype=np.float64)
        if dot_arr.shape[0] != n:
            raise ValueError(f"dot_counts length {dot_arr.shape[0]} must equal positions length {n}.")
        reproj_arr = np.where(np.isfinite(reproj_arr), np.maximum(reproj_arr, 0.0), 10.0)
        dot_arr = np.where(np.isfinite(dot_arr), dot_arr, 0.0)
        reproj_ref = max(1.0e-6, float(quality_reproj_ref_px))
        dot_norm = np.maximum(dot_arr / 10.0, 1.0e-3)
        quality_scale = 1.0 + (reproj_arr / reproj_ref) ** float(quality_reproj_pow) / (dot_norm ** float(quality_dot_pow))
        quality_scale = np.clip(quality_scale, 1.0, 1.0e6)
    filt_pos = np.zeros_like(pos, dtype=np.float64)
    vel = np.zeros_like(pos, dtype=np.float64)
    gated = 0
    total = 0
    init_n = max(1, min(int(init_samples), n - 1))
    for j in range(dim):
        R = float(max(1.0e-10, sigma_pos[j] ** 2))
        q = float(max(1.0e-10, sigma_acc[j] ** 2))
        F = np.array([[1.0, dt_f], [0.0, 1.0]], dtype=np.float64)
        G = np.array([[0.5 * dt_f * dt_f], [dt_f]], dtype=np.float64)
        Q = q * (G @ G.T)
        x = np.array([pos[0, j], 0.0], dtype=np.float64)
        if init_n >= 1:
            diffs = np.diff(pos[: init_n + 1, j]) / dt_f
            finite_diffs = diffs[np.isfinite(diffs)]
            if finite_diffs.size:
                x[1] = float(np.mean(finite_diffs))
        P = np.diag([R, max(R / max(dt_f * dt_f, 1.0e-12), 1.0e-6)])
        filt_pos[0, j] = x[0]
        vel[0, j] = x[1]
        for k in range(1, n):
            xp = F @ x
            Pp = F @ P @ F.T + Q
            innov = float(pos[k, j] - xp[0])
            Rk = float(R * quality_scale[k])
            if not math.isfinite(Rk):
                Rk = float(R * 1.0e6)
            S = float(Pp[0, 0] + Rk)
            if gate_sigma > 0.0:
                limit = float(gate_sigma) * math.sqrt(max(1.0e-12, S))
                if abs(innov) > limit:
                    innov = math.copysign(limit, innov)
                    gated += 1
                total += 1
            K = Pp[:, 0] / max(1.0e-12, S)
            x = xp + K * innov
            P = Pp - np.outer(K, Pp[0, :])
            filt_pos[k, j] = x[0]
            vel[k, j] = x[1]
    speed = np.linalg.norm(vel, axis=1)
    t = np.arange(n, dtype=np.float64) * dt_f
    gated_pct = 100.0 * float(gated) / max(1.0, float(total))
    return {
        "t": t,
        "position_est": filt_pos,
        "velocity_vec": vel,
        "speed": speed,
        "info": {
            "filter_kind": "causal_cv_kalman",
            "sigma_pos_mean": float(np.mean(sigma_pos)),
            "sigma_acc_mean": float(np.mean(sigma_acc)),
            "gated_pct": float(gated_pct),
        },
    }


def ls_slope_valid(x: np.ndarray, window: int, dt: float) -> np.ndarray:
    """Least-squares slope over a centered sliding window ("valid" only).

    For samples y[k] with k=-m..m, the best-fit slope b in y≈a+b*k is:
      b = sum(k*y[k]) / sum(k^2)
    Convert to per-second by dividing by dt.

    Returns an array with length N-window+1 (or shape (N-window+1,D) for 2D inputs).
    """
    w = int(window)
    if w < 3:
        if x.ndim == 1:
            return np.array([], dtype=np.float64)
        if x.ndim == 2:
            return np.zeros((0, x.shape[1]), dtype=np.float64)
        raise ValueError("ls_slope_valid supports 1D or 2D arrays.")
    if w % 2 == 0:
        raise ValueError("ls_slope_valid requires an odd window length.")
    if not (math.isfinite(float(dt)) and float(dt) > 0.0):
        raise ValueError("dt must be finite and > 0.")

    if x.ndim == 1:
        if x.size < w:
            return np.array([], dtype=np.float64)
        m = (w - 1) // 2
        k = np.arange(-m, m + 1, dtype=np.float64)
        denom = float(np.sum(k * k))
        denom = max(1e-12, denom)
        ker = (k / denom) / float(dt)
        return np.convolve(x.astype(np.float64), ker[::-1], mode="valid")

    if x.ndim == 2:
        if x.shape[0] < w:
            return np.zeros((0, x.shape[1]), dtype=np.float64)
        cols = []
        for j in range(x.shape[1]):
            cols.append(ls_slope_valid(x[:, j], w, dt))
        return np.stack(cols, axis=1)

    raise ValueError("ls_slope_valid supports 1D or 2D arrays.")

def plot_error(
    out_path: Path,
    t: np.ndarray,
    err_abs: np.ndarray,
    err_pct: Optional[np.ndarray],
    title: str,
    ylabel_abs: str,
    ylabel_pct: str = "Error (%)",
):
    """Save an absolute-error plot, optionally with percentage error below it."""
    if err_pct is None:
        plt.figure(figsize=(10, 4))
        plt.plot(t, err_abs, linewidth=1.8, color="tab:red")
        plt.title(title)
        plt.xlabel("Time (s)")
        plt.ylabel(ylabel_abs)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=200)
        plt.close()
        return

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(t, err_abs, linewidth=1.6, color="tab:red")
    ax[0].set_ylabel(ylabel_abs)
    ax[0].grid(True, alpha=0.3)
    ax[0].set_title(title)
    ax[1].plot(t, err_pct, linewidth=1.6, color="tab:blue")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel(ylabel_pct)
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def run_tracking_and_plots(
    test_dir: Path,
    dot_layout: Sequence[DotSpec],
    cam: CameraSpec,
    ball: BallSpec,
    fps: float,
    rpm_true: float,
    axis_true: np.ndarray,
    pose_method: str = "pnp",
    omega_inst_window_s: float = 0.2,
    omega_smooth_window_s: float = 1.0,
    dot_detection_mode: str = "blob_assign",
    dot_tol: int = 20,
    dot_track_radius_px: float = 0.0,
    circle_compensate_mode: str = "none",
    pnp_max_rim_ratio: float = 0.98,
    pnp_use_ransac: bool = False,
    pnp_max_pred_err_px: float = 0.0,
    spherelift_min_view_cos: float = 0.35,
    ortho_track_xy_rot_deg: int = 0,
    overlay_fps: float = 0.0,
    overlay_axis_mode: str = "3d",
    overlay_estimator: str = "kalman",
    truth_rotations_cb: Optional[Sequence[np.ndarray]] = None,
    rpm_true_per_frame: Optional[np.ndarray] = None,
    axis_true_per_frame: Optional[np.ndarray] = None,
    tvec_true_per_frame: Optional[np.ndarray] = None,
    ball_center_true_px_per_frame: Optional[np.ndarray] = None,
    circle_detector: Optional[Callable[[np.ndarray], Optional[Tuple[float, float, float]]]] = None,
    frames_subdir: str = "frames",
) -> Dict[str, float]:
    """Run the full offline tracking pipeline on rendered frames and export results."""
    frames_dir = test_dir / str(frames_subdir)
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("frame_*.jpeg"))
    if not frame_paths:
        raise RuntimeError(f"No frames found in {frames_dir}")

    K = camera_matrix(cam)
    dist = np.zeros((4, 1), dtype=np.float64)

    dt = 1.0 / max(1e-12, float(fps))

    pose_method = str(pose_method).strip().lower()
    if pose_method not in ("pnp", "spherelift", "ortho_track"):
        raise ValueError("--pose-method must be 'pnp', 'spherelift', or 'ortho_track'.")
    use_pnp = pose_method == "pnp"
    use_spherelift = pose_method == "spherelift"
    use_ortho_track = pose_method == "ortho_track"

    dot_detection_mode = str(dot_detection_mode or "bgr_threshold").strip().lower()
    if dot_detection_mode not in ("bgr_threshold", "blob_assign", "blob", "geom_assign"):
        raise ValueError("dot_detection_mode must be 'bgr_threshold', 'blob_assign', 'blob', or 'geom_assign'.")
    if dot_detection_mode == "blob" and not use_ortho_track:
        raise ValueError("dot_detection_mode='blob' is only valid with pose_method='ortho_track'.")
    if dot_detection_mode == "geom_assign" and not use_pnp:
        raise ValueError("dot_detection_mode='geom_assign' is only valid with pose_method='pnp'.")

    rot_deg = int(ortho_track_xy_rot_deg)
    if rot_deg not in (0, 90, 180, 270):
        raise ValueError("ortho_track_xy_rot_deg must be one of {0,90,180,270}.")

    circles_raw = []
    dots_raw_per_frame = []
    dot_counts: List[int] = []
    t_circle_s = 0.0
    t_dots_s = 0.0
    R_pnp: List[np.ndarray] = []
    tvecs = np.zeros((0, 3), dtype=np.float64)
    reproj_rms_pnp_px: List[float] = []
    t_pose_pnp_s = 0.0

    if dot_detection_mode == "geom_assign":
        prev_circle = None
        prev_dots: Optional[Dict[str, Tuple[float, float]]] = None
        prev_rvec: Optional[np.ndarray] = None
        prev_tvec: Optional[np.ndarray] = None
        tvec_list: List[np.ndarray] = []
        for p in frame_paths:
            frame = cv2.imread(str(p))
            if frame is None:
                raise RuntimeError(f"Failed to read: {p}")
            t0 = time.perf_counter()
            detector = circle_detector if circle_detector is not None else detect_ball_circle
            circle = detector(frame)
            t_circle_s += float(time.perf_counter() - t0)
            if circle is None:
                raise RuntimeError(f"Ball circle not detected: {p}")
            circles_raw.append(circle)

            cx, cy, r = float(circle[0]), float(circle[1]), float(circle[2])
            roi = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.circle(roi, (int(round(cx)), int(round(cy))), int(round(r * 0.985)), 255, -1)
            x1 = max(0, int(math.floor(cx - r - 6.0)))
            x2 = min(frame.shape[1], int(math.ceil(cx + r + 7.0)))
            y1 = max(0, int(math.floor(cy - r - 6.0)))
            y2 = min(frame.shape[0], int(math.ceil(cy + r + 7.0)))
            frame_patch = frame[y1:y2, x1:x2]
            roi_patch = roi[y1:y2, x1:x2]

            t_circle_cm = translation_from_circle(cam, ball_radius_cm=ball.radius_cm, circle=circle)
            if t_circle_cm is None:
                raise RuntimeError("Failed to estimate translation from detected circle.")
            R_pred = _predict_next_rotation(R_pnp)
            use_geom_prediction = R_pred is not None and len(R_pnp) >= 2
            guide_radius_now = max(18.0, 0.28 * float(r))

            t1 = time.perf_counter()
            cand_sets_patch = build_geom_assign_candidate_sets_patch(
                frame_patch,
                dot_layout,
                K,
                (cx - x1, cy - y1, r),
                roi_patch,
                R_pred if use_geom_prediction else None,
                np.asarray(t_circle_cm, dtype=np.float64).reshape(3, 1),
                dot_tol=int(dot_tol),
                guide_radius_px=float(guide_radius_now),
            )
            t_dots_s += float(time.perf_counter() - t1)
            t2 = time.perf_counter()
            best = None
            best_score = float("inf")
            for _tag, dots_patch in cand_sets_patch:
                dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
                dots_use = dots
                if pnp_max_rim_ratio is not None and float(pnp_max_rim_ratio) < 1.0:
                    rr = max(1.0e-9, float(r))
                    scored = []
                    for dot_id, (u, v) in dots.items():
                        ratio = math.hypot(float(u) - cx, float(v) - cy) / rr
                        scored.append((float(ratio), dot_id, float(u), float(v)))
                    scored.sort(key=lambda item: item[0])
                    keep = [(dot_id, (u, v)) for (ratio, dot_id, u, v) in scored if ratio <= float(pnp_max_rim_ratio)]
                    if len(keep) >= 4:
                        dots_use = dict(keep)
                    elif len(scored) >= 4:
                        dots_use = {dot_id: (u, v) for (_, dot_id, u, v) in scored[:4]}
                solved_candidate = solve_pnp_from_dots_pruned(
                    dots_use,
                    dot_layout,
                    K,
                    dist,
                    prev_rvec=prev_rvec,
                    prev_tvec=prev_tvec,
                    use_ransac=bool(pnp_use_ransac or prev_rvec is not None),
                    max_pred_err_px=float(pnp_max_pred_err_px) if float(pnp_max_pred_err_px) > 0.0 else None,
                    prune_reproj_px=2.8,
                    max_prune_iters=3,
                )
                if solved_candidate is None:
                    continue
                cand_score = candidate_pose_score(
                    float(solved_candidate[-1]),
                    np.asarray(solved_candidate[2], dtype=np.float64),
                    np.asarray(R_pred, dtype=np.float64) if use_geom_prediction else None,
                )
                if best is None or float(cand_score) < float(best_score):
                    best = (_tag, dots, solved_candidate)
                    best_score = float(cand_score)
            t_pose_pnp_s += float(time.perf_counter() - t2)
            if best is None:
                if prev_rvec is None or prev_tvec is None or not R_pnp:
                    raise RuntimeError("Geometry-first PnP failed (insufficient valid assignments).")
                R_pnp.append(np.asarray(R_pnp[-1], dtype=np.float64).copy())
                tvec_list.append(np.asarray(prev_tvec, dtype=np.float64).reshape(3).copy())
                reproj_rms_pnp_px.append(float("nan"))
                dots_raw_per_frame.append({})
                dot_counts.append(0)
                prev_circle = circle
                prev_dots = {}
                continue
            _best_tag, dots, solved = best
            rvec, tvec, R, kept_dots, reproj_rms = solved
            prev_rvec, prev_tvec = rvec, tvec
            R_pnp.append(R)
            tvec_list.append(tvec.reshape(3))
            reproj_rms_pnp_px.append(float(reproj_rms))
            dots_raw_per_frame.append(kept_dots)
            dot_counts.append(int(len(kept_dots)))
            prev_circle = circle
            prev_dots = kept_dots
        tvecs = np.stack(tvec_list, axis=0) if tvec_list else np.zeros((0, 3), dtype=np.float64)
    else:
        prev_circle = None
        prev_dots = None
        for p in frame_paths:
            frame = cv2.imread(str(p))
            if frame is None:
                raise RuntimeError(f"Failed to read: {p}")
            t0 = time.perf_counter()
            detector = circle_detector if circle_detector is not None else detect_ball_circle
            circle = detector(frame)
            t_circle_s += float(time.perf_counter() - t0)
            if circle is None:
                raise RuntimeError(f"Ball circle not detected: {p}")
            circles_raw.append(circle)
            cx, cy, r = float(circle[0]), float(circle[1]), float(circle[2])
            roi = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.circle(roi, (int(round(cx)), int(round(cy))), int(round(r * 0.985)), 255, -1)

            guide = None
            if dot_detection_mode != "blob" and float(dot_track_radius_px) > 1.0 and prev_circle is not None and prev_dots:
                cxp, cyp, rp = map(float, prev_circle)
                scale = float(r) / max(1e-9, float(rp))
                guide = {}
                for dot_id, (u_prev, v_prev) in prev_dots.items():
                    u_pred = float(cx) + (float(u_prev) - cxp) * scale
                    v_pred = float(cy) + (float(v_prev) - cyp) * scale
                    guide[str(dot_id)] = (u_pred, v_pred)

            if dot_detection_mode == "blob_assign":
                t1 = time.perf_counter()
                x1 = max(0, int(math.floor(cx - r - 6.0)))
                x2 = min(frame.shape[1], int(math.ceil(cx + r + 7.0)))
                y1 = max(0, int(math.floor(cy - r - 6.0)))
                y2 = min(frame.shape[0], int(math.ceil(cy + r + 7.0)))
                frame_patch = frame[y1:y2, x1:x2]
                roi_patch = roi[y1:y2, x1:x2]
                guide_patch = None
                if guide is not None:
                    guide_patch = {k: (float(u) - float(x1), float(v) - float(y1)) for k, (u, v) in guide.items()}
                dots_patch = detect_dot_centers_blob_assign(
                    frame_patch,
                    dot_layout,
                    roi_mask=roi_patch,
                    guide_centres=guide_patch,
                    guide_radius_px=float(dot_track_radius_px) if float(dot_track_radius_px) > 1.0 else None,
                )
                dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
                t_dots_s += float(time.perf_counter() - t1)
            elif dot_detection_mode == "blob":
                t1 = time.perf_counter()
                x1 = max(0, int(math.floor(cx - r - 6.0)))
                x2 = min(frame.shape[1], int(math.ceil(cx + r + 7.0)))
                y1 = max(0, int(math.floor(cy - r - 6.0)))
                y2 = min(frame.shape[0], int(math.ceil(cy + r + 7.0)))
                frame_patch = frame[y1:y2, x1:x2]
                roi_patch = roi[y1:y2, x1:x2]
                dots_patch = detect_dot_centers_blob(frame_patch, roi_mask=roi_patch)
                dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
                t_dots_s += float(time.perf_counter() - t1)
            else:
                t1 = time.perf_counter()
                dots = detect_dot_centers_bgr(
                    frame,
                    dot_layout,
                    tol=int(dot_tol),
                    roi_mask=roi,
                    guide_centres=guide,
                    guide_radius_px=float(dot_track_radius_px) if float(dot_track_radius_px) > 1.0 else None,
                )
                t_dots_s += float(time.perf_counter() - t1)
            dots_raw_per_frame.append(dots)
            dot_counts.append(int(len(dots)))
            prev_circle = circle
            prev_dots = dots

    circle_compensate_mode = str(circle_compensate_mode or "none").strip().lower()
    if circle_compensate_mode not in ("none", "truth", "detected_ref"):
        raise ValueError("circle_compensate_mode must be 'none', 'truth', or 'detected_ref'.")

    circles = circles_raw
    dots_per_frame = dots_raw_per_frame
    if circle_compensate_mode == "truth":
        cx_t, cy_t = float(ball.center_px[0]), float(ball.center_px[1])
        r_t = float(ball.radius_px)
        circles = [(cx_t, cy_t, r_t) for _ in circles_raw]
        dots_corr = []
        for (cx, cy, r), dots in zip(circles_raw, dots_raw_per_frame):
            s = r_t / max(1e-9, float(r))
            d2 = {dot_id: (cx_t + (float(u) - float(cx)) * s, cy_t + (float(v) - float(cy)) * s) for dot_id, (u, v) in dots.items()}
            dots_corr.append(d2)
        dots_per_frame = dots_corr
    elif circle_compensate_mode == "detected_ref":
        c_arr = np.array(circles_raw, dtype=np.float64)
        cx_ref = float(np.median(c_arr[:, 0]))
        cy_ref = float(np.median(c_arr[:, 1]))
        r_ref = float(np.median(c_arr[:, 2]))
        if not (math.isfinite(cx_ref) and math.isfinite(cy_ref) and math.isfinite(r_ref) and r_ref > 1.0):
            raise RuntimeError("Invalid detected reference circle for compensation.")
        circles = [(cx_ref, cy_ref, r_ref) for _ in circles_raw]
        dots_corr = []
        for (cx, cy, r), dots in zip(circles_raw, dots_raw_per_frame):
            s = r_ref / max(1e-9, float(r))
            d2 = {
                dot_id: (cx_ref + (float(u) - float(cx)) * s, cy_ref + (float(v) - float(cy)) * s)
                for dot_id, (u, v) in dots.items()
            }
            dots_corr.append(d2)
        dots_per_frame = dots_corr

    n_frames = int(len(circles))
    t_full = np.arange(n_frames, dtype=np.float64) * dt

    # 3D pose per frame (PnP)
    if use_pnp and dot_detection_mode != "geom_assign":
        prev_rvec = None
        prev_tvec = None
        tvec_list = []
        for circle, dots in zip(circles, dots_per_frame):
            # Reduce bias from partially-clipped dots near the silhouette rim.
            # Rather than falling back to *all* dots (which can reintroduce outliers), keep at least the best 4
            # (closest to the sphere centre) if the threshold would remove too many.
            dots_use = dots
            if pnp_max_rim_ratio is not None and float(pnp_max_rim_ratio) < 1.0:
                cx, cy, r = float(circle[0]), float(circle[1]), float(circle[2])
                r = max(1e-9, r)
                scored = []
                for dot_id, (u, v) in dots.items():
                    ratio = math.hypot(float(u) - cx, float(v) - cy) / r
                    scored.append((float(ratio), dot_id, float(u), float(v)))
                scored.sort(key=lambda x: x[0])

                keep = [(dot_id, (u, v)) for (ratio, dot_id, u, v) in scored if ratio <= float(pnp_max_rim_ratio)]
                if len(keep) >= 4:
                    dots_use = dict(keep)
                elif len(scored) >= 4:
                    dots_use = {dot_id: (u, v) for (_, dot_id, u, v) in scored[:4]}

            t0 = time.perf_counter()
            solved = solve_pnp_from_dots(
                dots_use,
                dot_layout,
                K,
                dist,
                prev_rvec=prev_rvec,
                prev_tvec=prev_tvec,
                use_ransac=bool(pnp_use_ransac),
                max_pred_err_px=float(pnp_max_pred_err_px) if float(pnp_max_pred_err_px) > 0.0 else None,
            )
            t_pose_pnp_s += float(time.perf_counter() - t0)
            if solved is None:
                raise RuntimeError("PnP failed (insufficient visible dots?)")
            rvec, tvec, R = solved
            prev_rvec, prev_tvec = rvec, tvec
            R_pnp.append(R)
            tvec_list.append(tvec.reshape(3))

            # Per-frame reprojection RMS (px) as a measurement-noise proxy (independent of true RPM/axis).
            try:
                id_to_dot = {d.dot_id: d for d in dot_layout}
                ids = [dot_id for dot_id in dots_use.keys() if dot_id in id_to_dot]
                if len(ids) >= 4:
                    obj = np.array([id_to_dot[i].pos_cm for i in ids], dtype=np.float64).reshape(-1, 3)
                    img = np.array([dots_use[i] for i in ids], dtype=np.float64).reshape(-1, 2)
                    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
                    uv = proj.reshape(-1, 2).astype(np.float64)
                    e = np.linalg.norm(uv - img, axis=1)
                    reproj_rms_pnp_px.append(float(np.sqrt(np.mean(e * e))))
            except Exception:
                pass
        tvecs = np.stack(tvec_list, axis=0)

    # 3D pose per frame (Sphere-lift)
    R_sphere: List[np.ndarray] = []
    t_sphere = np.zeros((0, 3), dtype=np.float64)
    reproj_rms_sphere_px: List[float] = []
    t_pose_sphere_s = 0.0
    if use_spherelift:
        t_list = []
        for circle, dots in zip(circles, dots_per_frame):
            t0 = time.perf_counter()
            pose = estimate_pose_sphere_lift(
                cam=cam,
                circle=circle,
                img_points_by_id=dots,
                dot_layout=dot_layout,
                ball_radius_cm=ball.radius_cm,
                min_view_cos=float(spherelift_min_view_cos),
            )
            t_pose_sphere_s += float(time.perf_counter() - t0)
            if pose is None:
                raise RuntimeError("Sphere-lift pose estimate failed.")
            R_cb, t_cm = pose
            R_sphere.append(R_cb)
            t_list.append(t_cm.reshape(3))

            # Per-frame reprojection RMS (px) for the dots that pass the same view-cos filter.
            try:
                t_cm = t_cm.reshape(3, 1)
                id_to_dot = {d.dot_id: d for d in dot_layout}
                ids = [dot_id for dot_id in dots.keys() if dot_id in id_to_dot]
                if len(ids) >= 3:
                    obj = []
                    img = []
                    for dot_id in ids:
                        P = ray_sphere_intersection(cam, t_cm=t_cm, ball_radius_cm=ball.radius_cm, uv_px=dots[dot_id])
                        if P is None:
                            continue
                        p_rel = P.reshape(3) - t_cm.reshape(3)
                        view_cos = float(
                            np.dot(p_rel, -P.reshape(3))
                            / (max(1e-12, np.linalg.norm(p_rel)) * max(1e-12, np.linalg.norm(P.reshape(3))))
                        )
                        if view_cos < float(spherelift_min_view_cos):
                            continue
                        obj.append(id_to_dot[dot_id].pos_cm)
                        img.append(dots[dot_id])
                    if len(obj) >= 3:
                        obj_np = np.array(obj, dtype=np.float64).reshape(-1, 3)
                        img_np = np.array(img, dtype=np.float64).reshape(-1, 2)
                        P_cam = (R_cb @ obj_np.T).T + t_cm.reshape(3)
                        uv = project_points(P_cam, K)
                        e = np.linalg.norm(uv - img_np, axis=1)
                        reproj_rms_sphere_px.append(float(np.sqrt(np.mean(e * e))))
            except Exception:
                pass
        t_sphere = np.stack(t_list, axis=0)

    # 3D pose per frame (Ortho-track, ID-free)
    R_track: List[np.ndarray] = []
    rigid_resid_unit_track: List[float] = []
    t_pose_track_s = 0.0
    if use_ortho_track:
        try:
            from scipy.optimize import linear_sum_assignment as _lsa  # type: ignore
        except Exception:
            _lsa = None

        def _dots_to_unit_sphere(circle: Tuple[float, float, float], dots: Dict[str, Tuple[float, float]]) -> np.ndarray:
            cx, cy, r_px = float(circle[0]), float(circle[1]), float(circle[2])
            r_px = max(1e-9, r_px)
            if not dots:
                return np.zeros((0, 3), dtype=np.float64)
            uv = np.array(list(dots.values()), dtype=np.float64).reshape(-1, 2)
            x = (uv[:, 0] - cx) / r_px
            y = (uv[:, 1] - cy) / r_px
            if rot_deg == 90:
                x, y = -y, x
            elif rot_deg == 180:
                x, y = -x, -y
            elif rot_deg == 270:
                x, y = y, -x

            rr = x * x + y * y
            # Clamp slight numerical overshoot near the rim (keeps more points without biasing z too much).
            rr_clip = np.minimum(rr, 0.999)
            over = rr > rr_clip
            if np.any(over):
                s = np.sqrt(rr_clip[over] / np.maximum(1e-12, rr[over]))
                x[over] *= s
                y[over] *= s
                rr = rr_clip

            z = -np.sqrt(np.maximum(0.0, 1.0 - rr))
            return np.stack([x, y, z], axis=1).astype(np.float64)

        pts3 = [_dots_to_unit_sphere(c, d) for c, d in zip(circles, dots_per_frame)]

        R_abs = np.eye(3, dtype=np.float64)
        Q_prev = np.eye(3, dtype=np.float64)
        R_track.append(R_abs.copy())
        rigid_resid_unit_track.append(float("nan"))
        for i in range(1, len(pts3)):
            t0 = time.perf_counter()
            A = pts3[i - 1]
            B = pts3[i]
            if A.shape[0] < 3 or B.shape[0] < 3:
                R_track.append(R_abs.copy())
                rigid_resid_unit_track.append(float("nan"))
                continue

            A_pred = (Q_prev @ A.T).T
            cost = np.linalg.norm(A_pred[:, None, :] - B[None, :, :], axis=2)

            # Gating threshold based on typical point spacing in B (independent of RPM).
            if B.shape[0] >= 4:
                Db = np.linalg.norm(B[:, None, :] - B[None, :, :], axis=2)
                np.fill_diagonal(Db, np.inf)
                dnn = float(np.median(np.min(Db, axis=1)))
            else:
                dnn = 1.0
            thr = float(np.clip(0.60 * dnn, 0.04, 0.80))

            if _lsa is not None:
                gated = cost.copy()
                gated[gated > thr] = 1e3
                r_ind, c_ind = _lsa(gated)
                aa = []
                bb = []
                for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
                    if float(cost[ri, ci]) <= thr:
                        aa.append(A[ri])
                        bb.append(B[ci])
                A_m = np.array(aa, dtype=np.float64)
                B_m = np.array(bb, dtype=np.float64)
            else:
                # Fallback: greedy assignment under the gate.
                pairs = []
                for ri in range(cost.shape[0]):
                    for ci in range(cost.shape[1]):
                        c = float(cost[ri, ci])
                        if c <= thr:
                            pairs.append((c, ri, ci))
                pairs.sort(key=lambda t: t[0])
                used_r = set()
                used_c = set()
                aa = []
                bb = []
                for _c, ri, ci in pairs:
                    if ri in used_r or ci in used_c:
                        continue
                    used_r.add(ri)
                    used_c.add(ci)
                    aa.append(A[ri])
                    bb.append(B[ci])
                A_m = np.array(aa, dtype=np.float64)
                B_m = np.array(bb, dtype=np.float64)

            if A_m.shape[0] < 3:
                Q = np.eye(3, dtype=np.float64)
            else:
                Q = _kabsch_rotation(A_m, B_m)

            Q_prev = Q
            if A_m.shape[0] >= 3:
                A_fit = (Q @ A_m.T).T
                rigid_resid_unit_track.append(float(np.sqrt(np.mean(np.sum((A_fit - B_m) ** 2, axis=1)))))
            else:
                rigid_resid_unit_track.append(float("nan"))
            t_pose_track_s += float(time.perf_counter() - t0)
            R_abs = Q @ R_abs
            R_track.append(R_abs.copy())

    if use_pnp:
        rotations_main = R_pnp
    elif use_spherelift:
        rotations_main = R_sphere
    else:
        rotations_main = R_track
    if len(rotations_main) != n_frames:
        raise RuntimeError("Pose length mismatch (pose vs frames).")

    pnp_spin = compute_spin_series_causal(R_pnp, float(fps)) if use_pnp else None
    sphere_spin = compute_spin_series_causal(R_sphere, float(fps)) if use_spherelift else None
    track_spin = compute_spin_series_causal(R_track, float(fps)) if use_ortho_track else None

    axis_pnp_raw = np.asarray(pnp_spin["axis_meas"], dtype=np.float64) if pnp_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_vec_pnp_raw = np.asarray(pnp_spin["omega_vec_meas"], dtype=np.float64) if pnp_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_pnp_raw = np.linalg.norm(omega_vec_pnp_raw, axis=1) if omega_vec_pnp_raw.size else np.zeros((0,), dtype=np.float64)
    rpm_pnp_raw = np.asarray(pnp_spin["rpm_meas"], dtype=np.float64) if pnp_spin is not None else np.zeros((0,), dtype=np.float64)
    omega_vec_pnp_main = np.asarray(pnp_spin["omega_vec_est"], dtype=np.float64) if pnp_spin is not None else np.zeros((0, 3), dtype=np.float64)
    rpm_pnp_main = np.asarray(pnp_spin["rpm_est"], dtype=np.float64) if pnp_spin is not None else np.zeros((0,), dtype=np.float64)

    axis_sphere_raw = np.asarray(sphere_spin["axis_meas"], dtype=np.float64) if sphere_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_vec_sphere_raw = np.asarray(sphere_spin["omega_vec_meas"], dtype=np.float64) if sphere_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_sphere_raw = np.linalg.norm(omega_vec_sphere_raw, axis=1) if omega_vec_sphere_raw.size else np.zeros((0,), dtype=np.float64)
    rpm_sphere_raw = np.asarray(sphere_spin["rpm_meas"], dtype=np.float64) if sphere_spin is not None else np.zeros((0,), dtype=np.float64)
    omega_vec_sphere_main = np.asarray(sphere_spin["omega_vec_est"], dtype=np.float64) if sphere_spin is not None else np.zeros((0, 3), dtype=np.float64)
    rpm_sphere_main = np.asarray(sphere_spin["rpm_est"], dtype=np.float64) if sphere_spin is not None else np.zeros((0,), dtype=np.float64)

    axis_track_raw = np.asarray(track_spin["axis_meas"], dtype=np.float64) if track_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_vec_track_raw = np.asarray(track_spin["omega_vec_meas"], dtype=np.float64) if track_spin is not None else np.zeros((0, 3), dtype=np.float64)
    omega_track_raw = np.linalg.norm(omega_vec_track_raw, axis=1) if omega_vec_track_raw.size else np.zeros((0,), dtype=np.float64)
    rpm_track_raw = np.asarray(track_spin["rpm_meas"], dtype=np.float64) if track_spin is not None else np.zeros((0,), dtype=np.float64)
    omega_vec_track_main = np.asarray(track_spin["omega_vec_est"], dtype=np.float64) if track_spin is not None else np.zeros((0, 3), dtype=np.float64)
    rpm_track_main = np.asarray(track_spin["rpm_est"], dtype=np.float64) if track_spin is not None else np.zeros((0,), dtype=np.float64)
    kf_info = (
        pnp_spin.get("kf_info")
        if pnp_spin is not None
        else sphere_spin.get("kf_info")
        if sphere_spin is not None
        else track_spin.get("kf_info")
        if track_spin is not None
        else {}
    )
    spin_meta = (
        pnp_spin.get("meta")
        if pnp_spin is not None
        else sphere_spin.get("meta")
        if sphere_spin is not None
        else track_spin.get("meta")
        if track_spin is not None
        else {}
    )
    spin_filter_label = "Causal Vector Alpha-Beta + Local LS"
    spin_filter_detail = (
        f"{spin_filter_label} "
        f"(alpha={float(kf_info.get('alpha', float('nan'))):.2f}, "
        f"beta={float(kf_info.get('beta', float('nan'))):.3f}, "
        f"gated={float(kf_info.get('gated_pct', float('nan'))):.1f}%)"
    )

    kf_info: Dict[str, float]
    if use_pnp and pnp_spin is not None:
        kf_info = dict(pnp_spin.get("kf_info", {}))
    elif use_spherelift and sphere_spin is not None:
        kf_info = dict(sphere_spin.get("kf_info", {}))
    elif use_ortho_track and track_spin is not None:
        kf_info = dict(track_spin.get("kf_info", {}))
    else:
        kf_info = {"Q": float("nan"), "R": float("nan"), "gated_pct": float("nan")}

    t_raw = (np.arange(max(0, n_frames - 1), dtype=np.float64) + 1.0) / float(fps)
    t_main = np.arange(int(n_frames), dtype=np.float64) / float(fps)
    t_omega = t_raw.copy()

    # 2D centre / trajectory (pixels)
    centres_px = np.array([[c[0], c[1], c[2]] for c in circles], dtype=np.float64)
    cx_px = centres_px[:, 0]
    cy_px = centres_px[:, 1]
    r_px = centres_px[:, 2]

    # Optional per-frame truth arrays supplied by the app export path.
    rpm_true_raw_series = None
    axis_true_raw_series = None
    if rpm_true_per_frame is not None:
        rpm_true_main_series = np.asarray(rpm_true_per_frame, dtype=np.float64).reshape(-1)
        if rpm_true_main_series.shape[0] != int(n_frames):
            raise ValueError(
                f"rpm_true_per_frame length {rpm_true_main_series.shape[0]} must equal n_frames {int(n_frames)}."
            )
        rpm_true_raw_series = np.asarray(rpm_true_main_series, dtype=np.float64)
    elif truth_rotations_cb is not None:
        if len(truth_rotations_cb) != int(n_frames):
            raise ValueError(
                f"truth_rotations_cb length {len(truth_rotations_cb)} must equal n_frames {int(n_frames)}."
            )
        axis_true_raw_series, omega_true_raw_series, _ = omega_from_rotations(
            truth_rotations_cb, fps=float(fps), baseline_frames=1
        )
        rpm_true_raw_series = np.abs(omega_true_raw_series) * 60.0 / (2.0 * math.pi)
        rpm_true_main_series = _prepend_first_sample(rpm_true_raw_series, n_frames)
    else:
        rpm_true_main_series = np.full((int(n_frames),), float(rpm_true), dtype=np.float64)

    if axis_true_per_frame is not None:
        axis_true_main_series = np.asarray(axis_true_per_frame, dtype=np.float64)
        if axis_true_main_series.shape != (int(n_frames), 3):
            raise ValueError(
                f"axis_true_per_frame shape {axis_true_main_series.shape} must equal ({int(n_frames)}, 3)."
            )
        axis_true_main_series = np.vstack([_unit(v) for v in axis_true_main_series])
        axis_true_raw_series = np.asarray(axis_true_main_series, dtype=np.float64)
    elif truth_rotations_cb is not None:
        if axis_true_raw_series is None:
            axis_true_raw_series, _, _ = omega_from_rotations(truth_rotations_cb, fps=float(fps), baseline_frames=1)
        axis_true_main_series = _prepend_first_sample(axis_true_raw_series, n_frames)
    else:
        axis_true_main_series = np.repeat(_unit(axis_true.astype(np.float64)).reshape(1, 3), int(n_frames), axis=0)

    def _rpm_err(rpm_est: np.ndarray, rpm_t: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rpm_est = np.asarray(rpm_est, dtype=np.float64).reshape(-1)
        if rpm_est.size == 0:
            return rpm_est.copy(), rpm_est.copy()
        if np.isscalar(rpm_t):
            rt = float(rpm_t)
            err_abs = np.abs(rpm_est - rt)
            err_pct = 100.0 * err_abs / max(1e-12, abs(rt))
            return err_abs, err_pct
        y = np.asarray(rpm_t, dtype=np.float64).reshape(-1)
        if y.shape[0] != rpm_est.shape[0]:
            raise ValueError(f"RPM truth length {y.shape[0]} != estimate length {rpm_est.shape[0]}")
        err_abs = np.abs(rpm_est - y)
        err_pct = 100.0 * err_abs / np.maximum(1e-12, np.abs(y))
        return err_abs, err_pct

    # Errors (RPM) — use time-varying truth if provided; otherwise scalar rpm_true.
    rpm_true_raw = rpm_true_raw_series if rpm_true_raw_series is not None else float(rpm_true)
    rpm_true_main = rpm_true_main_series if rpm_true_main_series is not None else float(rpm_true)

    rpm_err_abs_pnp_raw, rpm_err_pct_pnp_raw = _rpm_err(rpm_pnp_raw, rpm_true_raw)
    rpm_err_abs_pnp_main, rpm_err_pct_pnp_main = _rpm_err(rpm_pnp_main, rpm_true_main)

    rpm_err_abs_sphere_raw, rpm_err_pct_sphere_raw = _rpm_err(rpm_sphere_raw, rpm_true_raw)
    rpm_err_abs_sphere_main, rpm_err_pct_sphere_main = _rpm_err(rpm_sphere_main, rpm_true_main)

    rpm_err_abs_track_raw, rpm_err_pct_track_raw = _rpm_err(rpm_track_raw, rpm_true_raw)
    rpm_err_abs_track_main, rpm_err_pct_track_main = _rpm_err(rpm_track_main, rpm_true_main)

    # Keep the legacy omega_smooth_window_s argument only to preserve caller compatibility;
    # it now controls the velocity derivative window only, not the spin smoother.
    omega_smooth_window_s = float(omega_smooth_window_s)
    if not (math.isfinite(omega_smooth_window_s) and omega_smooth_window_s > 0.0):
        omega_smooth_window_s = 1.0
    smooth_w = max(5, int(round(omega_smooth_window_s * float(fps))))

    plots_dir = test_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Axis error (angle between) — use time-varying truth if available.
    axis_true_u = _unit(axis_true.astype(np.float64))
    axis_true_raw = axis_true_u if axis_true_raw_series is None else np.asarray(axis_true_raw_series, dtype=np.float64)
    axis_true_main = axis_true_main_series if axis_true_main_series is not None else axis_true_u

    def _axis_err_deg(est_axis: np.ndarray, true_axis: np.ndarray) -> np.ndarray:
        est_axis = np.asarray(est_axis, dtype=np.float64)
        if est_axis.size == 0:
            return np.array([], dtype=np.float64)
        if est_axis.ndim != 2 or est_axis.shape[1] != 3:
            raise ValueError("axis estimate must have shape (N,3)")
        est_u = est_axis / np.maximum(1e-12, np.linalg.norm(est_axis, axis=1))[:, None]
        if true_axis.ndim == 1:
            tru_u = _unit(true_axis.astype(np.float64)).reshape(1, 3)
            tru_u = np.repeat(tru_u, est_u.shape[0], axis=0)
        else:
            tru = np.asarray(true_axis, dtype=np.float64)
            if tru.shape != est_axis.shape:
                raise ValueError(f"axis truth shape {tru.shape} != estimate shape {est_axis.shape}")
            tru_u = tru / np.maximum(1e-12, np.linalg.norm(tru, axis=1))[:, None]
        d = np.abs(np.sum(est_u * tru_u, axis=1))
        d = np.clip(d, -1.0, 1.0)
        return np.degrees(np.arccos(d))

    def _axis_from_omega_vec(omega_vec: np.ndarray) -> np.ndarray:
        mag = np.linalg.norm(omega_vec, axis=1)
        mag = np.where(mag < 1e-12, 1e-12, mag)
        return omega_vec / mag[:, None]

    axis_pnp_main = _axis_from_omega_vec(omega_vec_pnp_main) if omega_vec_pnp_main.size else np.zeros((0, 3), dtype=np.float64)
    axis_sphere_main = (
        _axis_from_omega_vec(omega_vec_sphere_main) if omega_vec_sphere_main.size else np.zeros((0, 3), dtype=np.float64)
    )
    axis_track_main = (
        _axis_from_omega_vec(omega_vec_track_main) if omega_vec_track_main.size else np.zeros((0, 3), dtype=np.float64)
    )

    axis_err_deg_pnp_raw = _axis_err_deg(axis_pnp_raw, axis_true_raw)
    axis_err_deg_sphere_raw = _axis_err_deg(axis_sphere_raw, axis_true_raw)
    axis_err_deg_track_raw = _axis_err_deg(axis_track_raw, axis_true_raw)
    axis_err_deg_pnp_main = _axis_err_deg(axis_pnp_main, axis_true_main)
    axis_err_deg_sphere_main = _axis_err_deg(axis_sphere_main, axis_true_main)
    axis_err_deg_track_main = _axis_err_deg(axis_track_main, axis_true_main)

    axis_err_pct_pnp_raw = 100.0 * axis_err_deg_pnp_raw / 180.0
    axis_err_pct_sphere_raw = 100.0 * axis_err_deg_sphere_raw / 180.0
    axis_err_pct_track_raw = 100.0 * axis_err_deg_track_raw / 180.0
    axis_err_pct_pnp_main = 100.0 * axis_err_deg_pnp_main / 180.0
    axis_err_pct_sphere_main = 100.0 * axis_err_deg_sphere_main / 180.0
    axis_err_pct_track_main = 100.0 * axis_err_deg_track_main / 180.0

    if use_pnp:
        plot_series(
            plots_dir / "rpm_pnp.png",
            t_main,
            y_true=rpm_true_main,
            y_est=rpm_pnp_main,
            title=f"Spin Rate (PnP / 3D) {spin_filter_detail}",
            ylabel="RPM",
        )
        plot_error(
            plots_dir / "rpm_pnp_error.png",
            t_main,
            err_abs=rpm_err_abs_pnp_main,
            err_pct=rpm_err_pct_pnp_main,
            title=f"Spin Rate Error (PnP / 3D) {spin_filter_label}",
            ylabel_abs="Abs Error (RPM)",
        )
        plot_error(
            plots_dir / "axis_angle_error_pnp.png",
            t_main,
            err_abs=axis_err_deg_pnp_main,
            err_pct=axis_err_pct_pnp_main,
            title=f"Spin Axis Angular Error (PnP / 3D) {spin_filter_label}",
            ylabel_abs="Angle Error (deg)",
            ylabel_pct="Error (% of 180°)",
        )

    if use_spherelift:
        plot_series(
            plots_dir / "rpm_spherelift.png",
            t_main,
            y_true=rpm_true_main,
            y_est=rpm_sphere_main,
            title=f"Spin Rate (Sphere-lift / 2D) {spin_filter_detail}",
            ylabel="RPM",
        )
        plot_error(
            plots_dir / "rpm_spherelift_error.png",
            t_main,
            err_abs=rpm_err_abs_sphere_main,
            err_pct=rpm_err_pct_sphere_main,
            title=f"Spin Rate Error (Sphere-lift / 2D) {spin_filter_label}",
            ylabel_abs="Abs Error (RPM)",
        )
        plot_error(
            plots_dir / "axis_angle_error_spherelift.png",
            t_main,
            err_abs=axis_err_deg_sphere_main,
            err_pct=axis_err_pct_sphere_main,
            title=f"Spin Axis Angular Error (Sphere-lift / 2D) {spin_filter_label}",
            ylabel_abs="Angle Error (deg)",
            ylabel_pct="Error (% of 180°)",
        )

    if use_ortho_track:
        plot_series(
            plots_dir / "rpm_ortho_track.png",
            t_main,
            y_true=rpm_true_main,
            y_est=rpm_track_main,
            title=f"Spin Rate (Ortho-track / 2D) {spin_filter_detail}",
            ylabel="RPM",
        )
        plot_error(
            plots_dir / "rpm_ortho_track_error.png",
            t_main,
            err_abs=rpm_err_abs_track_main,
            err_pct=rpm_err_pct_track_main,
            title=f"Spin Rate Error (Ortho-track / 2D) {spin_filter_label}",
            ylabel_abs="Abs Error (RPM)",
        )
        plot_error(
            plots_dir / "axis_angle_error_ortho_track.png",
            t_main,
            err_abs=axis_err_deg_track_main,
            err_pct=axis_err_pct_track_main,
            title=f"Spin Axis Angular Error (Ortho-track / 2D) {spin_filter_label}",
            ylabel_abs="Angle Error (deg)",
            ylabel_pct="Error (% of 180°)",
        )

    # Ground-truth params
    params = json.loads((test_dir / "params.json").read_text(encoding="utf-8"))
    tvec_true = np.array(params["camera_tvec_cm"], dtype=np.float64).reshape(3)
    ball_center_true_px = np.array(params["ball_center_px"], dtype=np.float64).reshape(2)
    if tvec_true_per_frame is not None:
        tvec_true_series = np.asarray(tvec_true_per_frame, dtype=np.float64)
        if tvec_true_series.shape != (n_frames, 3):
            raise ValueError(f"tvec_true_per_frame must have shape ({n_frames},3); got {tvec_true_series.shape}")
    else:
        tvec_true_series = np.repeat(tvec_true.reshape(1, 3), n_frames, axis=0)
    if ball_center_true_px_per_frame is not None:
        ball_center_true_series = np.asarray(ball_center_true_px_per_frame, dtype=np.float64)
        if ball_center_true_series.shape != (n_frames, 2):
            raise ValueError(
                f"ball_center_true_px_per_frame must have shape ({n_frames},2); got {ball_center_true_series.shape}"
            )
    else:
        ball_center_true_series = np.repeat(ball_center_true_px.reshape(1, 2), n_frames, axis=0)

    # Velocity series (shared for 3D + 2D) - causal full-length estimates
    speed_init_samples = max(2, int(smooth_w))
    v_ref_cm_s = float(params["spin_rpm"]) * 2.0 * math.pi / 60.0 * float(params["ball_radius_cm"])

    def _speed_pct(err_abs: np.ndarray, truth_speed: np.ndarray, fallback_ref: float) -> np.ndarray:
        denom = np.where(np.abs(truth_speed) > 1e-9, np.abs(truth_speed), float(fallback_ref))
        return 100.0 * err_abs / np.maximum(1e-12, denom)

    speed_true_cm_series = compute_speed_series_causal(tvec_true_series, dt, init_samples=speed_init_samples)
    speed_true_px_series = compute_speed_series_causal(ball_center_true_series, dt, init_samples=speed_init_samples)
    t_vel = np.asarray(speed_true_cm_series["t"], dtype=np.float64)
    t_vel_px = np.asarray(speed_true_px_series["t"], dtype=np.float64)
    v_true_cm_s = np.asarray(speed_true_cm_series["speed"], dtype=np.float64)
    v_true_px_s = np.asarray(speed_true_px_series["speed"], dtype=np.float64)

    tvec_err_pnp_cm = np.array([], dtype=np.float64)
    tvec_err_sphere_cm = np.array([], dtype=np.float64)
    v_cm_s = np.array([], dtype=np.float64)
    v2_cm_s = np.array([], dtype=np.float64)
    v_err_abs = np.array([], dtype=np.float64)
    v_pct = np.array([], dtype=np.float64)

    if use_pnp:
        plt.figure(figsize=(10, 4))
        plt.plot(t_full, tvecs[:, 0], label="X_cm", linewidth=1.4)
        plt.plot(t_full, tvecs[:, 1], label="Y_cm", linewidth=1.4)
        plt.plot(t_full, tvecs[:, 2], label="Z_cm", linewidth=1.4)
        plt.plot(t_full, tvec_true_series[:, 0], color="k", linestyle="--", linewidth=0.9, label="X_true")
        plt.plot(t_full, tvec_true_series[:, 1], color="0.35", linestyle="--", linewidth=0.9, label="Y_true")
        plt.plot(t_full, tvec_true_series[:, 2], color="0.6", linestyle="--", linewidth=0.9, label="Z_true")
        plt.title("Estimated Translation tvec (PnP)")
        plt.xlabel("Time (s)")
        plt.ylabel("tvec (cm)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(plots_dir / "tvec_pnp.png"), dpi=200)
        plt.close()

        tvec_err_pnp_cm = np.linalg.norm(tvecs - tvec_true_series, axis=1)
        tvec_err_pnp_pct = 100.0 * tvec_err_pnp_cm / np.maximum(1e-12, np.linalg.norm(tvec_true_series, axis=1))
        plot_error(
            plots_dir / "tvec_pnp_error.png",
            t_full,
            err_abs=tvec_err_pnp_cm,
            err_pct=tvec_err_pnp_pct,
            title="Translation Error Magnitude (PnP / 3D)",
            ylabel_abs="Abs Error (cm)",
            ylabel_pct="Error (% of ||t||)",
        )

        speed_est_cm_series = compute_speed_series_causal(
            tvecs,
            dt,
            init_samples=speed_init_samples,
            reproj_rms_px=np.asarray(reproj_rms_pnp_px, dtype=np.float64),
            dot_counts=np.asarray(dot_counts, dtype=np.float64),
            quality_reproj_ref_px=0.02,
            quality_reproj_pow=6.0,
            quality_dot_pow=3.0,
        )
        v_cm_s = np.asarray(speed_est_cm_series["speed"], dtype=np.float64)
        v_err_abs = np.abs(v_cm_s - v_true_cm_s)
        v_pct = _speed_pct(v_err_abs, v_true_cm_s, v_ref_cm_s)

        plt.figure(figsize=(10, 4))
        plt.plot(t_vel, v_cm_s, linewidth=1.6, label="estimated")
        plt.plot(t_vel, v_true_cm_s, linestyle="--", linewidth=1.2, label="true")
        plt.title("Estimated Ball Centre Speed (PnP / 3D) vs Time (Causal CV Kalman)")
        plt.xlabel("Time (s)")
        plt.ylabel("Speed (cm/s)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(plots_dir / "speed_pnp_cm_s.png"), dpi=200)
        plt.close()

        plot_error(
            plots_dir / "speed_pnp_error.png",
            t_vel,
            err_abs=v_err_abs,
            err_pct=v_pct,
            title="Ball Centre Speed Error (PnP / 3D)",
            ylabel_abs="Abs Error (cm/s)",
            ylabel_pct="Error (%)",
        )

    if use_spherelift:
        plt.figure(figsize=(10, 4))
        plt.plot(t_full, t_sphere[:, 0], label="X_cm", linewidth=1.4)
        plt.plot(t_full, t_sphere[:, 1], label="Y_cm", linewidth=1.4)
        plt.plot(t_full, t_sphere[:, 2], label="Z_cm", linewidth=1.4)
        plt.plot(t_full, tvec_true_series[:, 0], color="k", linestyle="--", linewidth=0.9, label="X_true")
        plt.plot(t_full, tvec_true_series[:, 1], color="0.35", linestyle="--", linewidth=0.9, label="Y_true")
        plt.plot(t_full, tvec_true_series[:, 2], color="0.6", linestyle="--", linewidth=0.9, label="Z_true")
        plt.title("Estimated Translation tvec (Sphere-lift / 2D)")
        plt.xlabel("Time (s)")
        plt.ylabel("tvec (cm)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(plots_dir / "tvec_spherelift.png"), dpi=200)
        plt.close()

        tvec_err_sphere_cm = np.linalg.norm(t_sphere - tvec_true_series, axis=1)
        tvec_err_sphere_pct = 100.0 * tvec_err_sphere_cm / np.maximum(1e-12, np.linalg.norm(tvec_true_series, axis=1))
        plot_error(
            plots_dir / "tvec_spherelift_error.png",
            t_full,
            err_abs=tvec_err_sphere_cm,
            err_pct=tvec_err_sphere_pct,
            title="Translation Error Magnitude (Sphere-lift / 2D)",
            ylabel_abs="Abs Error (cm)",
            ylabel_pct="Error (% of ||t||)",
        )

        speed_sphere_series = compute_speed_series_causal(t_sphere, dt, init_samples=speed_init_samples)
        v2_cm_s = np.asarray(speed_sphere_series["speed"], dtype=np.float64)
        v2_err_abs = np.abs(v2_cm_s - v_true_cm_s)
        v2_pct = _speed_pct(v2_err_abs, v_true_cm_s, v_ref_cm_s)
        plt.figure(figsize=(10, 4))
        plt.plot(t_vel, v2_cm_s, linewidth=1.6, label="estimated")
        plt.plot(t_vel, v_true_cm_s, linestyle="--", linewidth=1.2, label="true")
        plt.title("Estimated Ball Centre Speed (Sphere-lift / 2D) vs Time (Causal CV Kalman)")
        plt.xlabel("Time (s)")
        plt.ylabel("Speed (cm/s)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(plots_dir / "speed_spherelift_cm_s.png"), dpi=200)
        plt.close()
        plot_error(
            plots_dir / "speed_spherelift_error.png",
            t_vel,
            err_abs=v2_err_abs,
            err_pct=v2_pct,
            title="Ball Centre Speed Error (Sphere-lift / 2D)",
            ylabel_abs="Abs Error (cm/s)",
            ylabel_pct="Error (%)",
        )

    # 2D centre trajectory + velocity (pixels)
    plt.figure(figsize=(6, 6))
    plt.plot(cx_px, cy_px, linewidth=1.4, label="estimated")
    plt.plot(ball_center_true_series[:, 0], ball_center_true_series[:, 1], linestyle="--", linewidth=1.2, label="true")
    plt.title("2D Ball Centre Trajectory (pixels)")
    plt.xlabel("cx (px)")
    plt.ylabel("cy (px)")
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(plots_dir / "trajectory_2d_px.png"), dpi=200)
    plt.close()

    cx_err_abs = np.abs(cx_px - ball_center_true_series[:, 0])
    cy_err_abs = np.abs(cy_px - ball_center_true_series[:, 1])
    cx_err_pct = 100.0 * cx_err_abs / np.maximum(1e-12, np.abs(ball_center_true_series[:, 0]))
    cy_err_pct = 100.0 * cy_err_abs / np.maximum(1e-12, np.abs(ball_center_true_series[:, 1]))

    plot_error(
        plots_dir / "center_x_error.png",
        t_full,
        err_abs=cx_err_abs,
        err_pct=cx_err_pct,
        title="Ball Centre X Error (pixels)",
        ylabel_abs="Abs Error (px)",
    )
    plot_error(
        plots_dir / "center_y_error.png",
        t_full,
        err_abs=cy_err_abs,
        err_pct=cy_err_pct,
        title="Ball Centre Y Error (pixels)",
        ylabel_abs="Abs Error (px)",
    )

    center_est_px = np.stack([cx_px, cy_px], axis=1)
    speed_est_px_series = compute_speed_series_causal(
        center_est_px,
        dt,
        init_samples=speed_init_samples,
        reproj_rms_px=np.asarray(reproj_rms_pnp_px, dtype=np.float64) if len(reproj_rms_pnp_px) == center_est_px.shape[0] else None,
        dot_counts=np.asarray(dot_counts, dtype=np.float64) if len(dot_counts) == center_est_px.shape[0] else None,
        quality_reproj_ref_px=0.02,
        quality_reproj_pow=6.0,
        quality_dot_pow=3.0,
    )
    v_px_s = np.asarray(speed_est_px_series["speed"], dtype=np.float64)
    v_px_err_abs = np.abs(v_px_s - v_true_px_s)
    v_ref_px_s = float(params["spin_rpm"]) * 2.0 * math.pi / 60.0 * float(params["ball_radius_px"])
    v_px_pct = _speed_pct(v_px_err_abs, v_true_px_s, v_ref_px_s)
    plt.figure(figsize=(10, 4))
    plt.plot(t_vel_px, v_px_s, linewidth=1.6, label="estimated")
    plt.plot(t_vel_px, v_true_px_s, linestyle="--", linewidth=1.2, label="true")
    plt.title("Estimated 2D Ball Centre Speed vs Time (Causal CV Kalman)")
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (px/s)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(plots_dir / "speed_2d_px_s.png"), dpi=200)
    plt.close()
    plot_error(
        plots_dir / "speed_2d_error.png",
        t_vel_px,
        err_abs=v_px_err_abs,
        err_pct=v_px_pct,
        title="2D Ball Centre Speed Error",
        ylabel_abs="Abs Error (px/s)",
        ylabel_pct="Error (%)",
    )

    # Overlay video: detected circle + dots + centre + spin axis
    id_to_bgr = {d.dot_id: d.bgr for d in dot_layout}

    def _draw_axis_line(
        img: np.ndarray,
        tvec_cm: np.ndarray,
        axis_u: np.ndarray,
        color: Tuple[int, int, int],
        label: str,
    ) -> None:
        axis_u = _unit(axis_u.astype(np.float64))
        L = float(ball.radius_cm) * 1.35
        P_plus = (tvec_cm.reshape(3) + L * axis_u).reshape(1, 3)
        P0 = tvec_cm.reshape(1, 3)
        P_minus = (tvec_cm.reshape(3) - L * axis_u).reshape(1, 3)
        uv = project_points(np.vstack([P_plus, P0, P_minus]), K)
        p_plus = (int(round(float(uv[0, 0]))), int(round(float(uv[0, 1]))))
        p0 = (int(round(float(uv[1, 0]))), int(round(float(uv[1, 1]))))
        p_minus = (int(round(float(uv[2, 0]))), int(round(float(uv[2, 1]))))

        # Full axis line + direction arrow (+axis end).
        cv2.line(img, p_minus, p_plus, color, 2, lineType=cv2.LINE_AA)
        cv2.arrowedLine(img, p0, p_plus, color, 2, cv2.LINE_AA, 0, 0.18)
        cv2.circle(img, p_minus, 6, color, 2, lineType=cv2.LINE_AA)
        cv2.putText(
            img,
            label,
            (p_plus[0] + 6, p_plus[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            lineType=cv2.LINE_AA,
        )

    def _axis_to_image_xy(axis_u: np.ndarray) -> np.ndarray:
        """Map a camera-frame axis to raw-image XY for 2D overlays on ortho-track phone footage.

        Ortho-track can rotate normalized (x,y) by `ortho_track_xy_rot_deg` before back-projecting points to
        the unit sphere. That rotation aligns phone-recorded axes with the synthetic camera frame.

        For drawing a 2D axis line on the *raw phone frames*, we need the inverse mapping so the overlay
        aligns with the observed motion in the unrotated pixels.
        """
        a = _unit(axis_u.astype(np.float64)).copy()
        if not use_ortho_track:
            return a
        if rot_deg == 90:
            a[0], a[1] = a[1], -a[0]
        elif rot_deg == 180:
            a[0], a[1] = -a[0], -a[1]
        elif rot_deg == 270:
            a[0], a[1] = -a[1], a[0]
        return a

    overlay_writer = None
    overlay_path = test_dir / "overlay.mp4"
    overlay_fps_target = float(overlay_fps)
    if overlay_fps_target <= 0.0:
        fps_overlay = float(fps)
    else:
        fps_overlay = max(1.0, min(overlay_fps_target, float(fps)))
    step_overlay = max(1, int(round(float(fps) / max(1.0, float(fps_overlay)))))
    # Use the actual frame size for the overlay writer (important for phone footage where cam params may not match).
    overlay_size = (int(cam.width_px), int(cam.height_px))
    if frame_paths:
        f0 = cv2.imread(str(frame_paths[0]))
        if f0 is not None:
            overlay_size = (int(f0.shape[1]), int(f0.shape[0]))
    overlay_writer, overlay_path = render_helpers.open_video_writer_with_path(test_dir / "overlay.mp4", fps_overlay, overlay_size)

    if overlay_writer is not None:
        overlay_estimator = "causal"

        if use_pnp:
            t_overlay = tvecs
            omega_vec_overlay = omega_vec_pnp_main
            axis_overlay = axis_pnp_main
        elif use_spherelift:
            t_overlay = t_sphere
            omega_vec_overlay = omega_vec_sphere_main
            axis_overlay = axis_sphere_main
        else:
            t_overlay = np.zeros((len(frame_paths), 3), dtype=np.float64)
            omega_vec_overlay = omega_vec_track_main
            axis_overlay = axis_track_main
        overlay_axis_mode = str(overlay_axis_mode or "3d").strip().lower()
        if overlay_axis_mode not in ("2d", "3d"):
            overlay_axis_mode = "3d"

        axis_true_pf = None
        if axis_true_per_frame is not None:
            axis_true_pf = np.asarray(axis_true_per_frame, dtype=np.float64)
            if axis_true_pf.ndim != 2 or axis_true_pf.shape[1] != 3 or axis_true_pf.shape[0] != len(frame_paths):
                raise ValueError(
                    f"axis_true_per_frame must have shape ({len(frame_paths)},3); got {axis_true_pf.shape}"
                )

        rpm_true_pf = None
        if rpm_true_per_frame is not None:
            rpm_true_pf = np.asarray(rpm_true_per_frame, dtype=np.float64).reshape(-1)
            if rpm_true_pf.shape[0] != len(frame_paths):
                raise ValueError(
                    f"rpm_true_per_frame must have length {len(frame_paths)}; got {rpm_true_pf.shape[0]}"
                )

        def _fmt_axis(u: np.ndarray) -> str:
            uu = _unit(np.asarray(u, dtype=np.float64).reshape(3))
            return f"[{uu[0]:+.3f}, {uu[1]:+.3f}, {uu[2]:+.3f}]"

        for i, p in enumerate(frame_paths):
            if step_overlay > 1 and (i % step_overlay) != 0:
                continue
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            img = frame.copy()

            cx, cy, r = circles_raw[i]
            cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(r)), (255, 0, 255), 2, lineType=cv2.LINE_AA)
            render_helpers.draw_cross(img, int(round(cx)), int(round(cy)), size=18, color=(0, 0, 255), thickness=2)

            for dot_id, (u, v) in dots_raw_per_frame[i].items():
                x = int(round(u))
                y = int(round(v))
                color = id_to_bgr.get(dot_id)
                if color is None:
                    if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                        bgr = img[y, x].tolist()
                        color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
                    else:
                        color = (0, 255, 255)
                cv2.circle(img, (x, y), 6, (0, 0, 0), 2, lineType=cv2.LINE_AA)
                cv2.circle(img, (x, y), 4, color, -1, lineType=cv2.LINE_AA)
                cv2.putText(
                    img,
                    dot_id[-2:],
                    (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    lineType=cv2.LINE_AA,
                )

            # True axis (yellow)
            axis_true_frame = axis_true_u
            if axis_true_pf is not None:
                # Instantaneous axis (if explicitly provided).
                axis_true_frame = _unit(axis_true_pf[i, :])
            elif axis_true_main_series is not None and int(axis_true_main_series.shape[0]) > 0:
                j = max(0, min(int(axis_true_main_series.shape[0]) - 1, int(i)))
                axis_true_frame = _unit(axis_true_main_series[j, :])
            axis_true_draw = _axis_to_image_xy(axis_true_frame)
            if overlay_axis_mode == "2d" or (not use_pnp and not use_spherelift):
                render_helpers.draw_axis_indicator_2d(img, (cx, cy), r, axis_true_draw, (0, 255, 255), "axis_true")
            else:
                _draw_axis_line(img, t_overlay[i], axis_true_frame, (0, 255, 255), "axis_true")

            # Estimated axis (cyan) once the causal filtered output is available for this frame.
            k = i
            rpm_est = None
            axis_est_frame = None
            axis_err_deg = None
            if 0 <= k < omega_vec_overlay.shape[0]:
                axis_est = axis_overlay[k]
                axis_est_frame = _unit(axis_est.astype(np.float64))
                axis_est_draw = _axis_to_image_xy(axis_est)
                if overlay_axis_mode == "2d" or (not use_pnp and not use_spherelift):
                    render_helpers.draw_axis_indicator_2d(img, (cx, cy), r, axis_est_draw, (255, 255, 0), "axis_est")
                else:
                    _draw_axis_line(img, t_overlay[i], axis_est, (255, 255, 0), "axis_est")
                rpm_est = float(np.linalg.norm(omega_vec_overlay[k]) * 60.0 / (2.0 * math.pi))
                c = float(np.clip(float(np.dot(axis_est_frame, axis_true_frame)), -1.0, 1.0))
                axis_err_deg = float(math.degrees(math.acos(abs(c))))

            rpm_true_txt = float(rpm_true)
            if rpm_true_pf is not None:
                rpm_true_txt = float(rpm_true_pf[i])
            elif rpm_true_main_series is not None and int(rpm_true_main_series.shape[0]) > 0:
                j = max(0, min(int(rpm_true_main_series.shape[0]) - 1, int(i)))
                rpm_true_txt = float(rpm_true_main_series[j])
            txt = f"RPM true={rpm_true_txt:.2f}"
            if rpm_est is not None and math.isfinite(rpm_est):
                txt += f"  est(CF)={rpm_est:.2f}"
            render_helpers.draw_frame_axes_legend(img, avoid_ball_center_px=ball.center_px)
            cv2.putText(img, txt, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, lineType=cv2.LINE_AA)
            cv2.putText(
                img,
                f"visible dots={len(dots_per_frame[i])}",
                (25, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                img,
                f"axis_true_cam={_fmt_axis(axis_true_frame)}",
                (25, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            if axis_est_frame is not None:
                extra = f"axis_est_cam={_fmt_axis(axis_est_frame)}"
                if axis_err_deg is not None and math.isfinite(axis_err_deg):
                    extra += f"  err={axis_err_deg:.2f} deg"
                cv2.putText(
                    img,
                    extra,
                    (25, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )
            overlay_writer.write(img)
        overlay_writer.release()

    if use_pnp:
        rpm_est_export = rpm_pnp_main
        axis_est_export = axis_pnp_main
        t_est_export = np.asarray(tvecs, dtype=np.float64)
        reproj_export = np.asarray(reproj_rms_pnp_px, dtype=np.float64).reshape(-1)
    elif use_spherelift:
        rpm_est_export = rpm_sphere_main
        axis_est_export = axis_sphere_main
        t_est_export = np.asarray(t_sphere, dtype=np.float64)
        reproj_export = np.asarray(reproj_rms_sphere_px, dtype=np.float64).reshape(-1)
    else:
        rpm_est_export = rpm_track_main
        axis_est_export = axis_track_main
        t_est_export = np.full((int(n_frames), 3), float("nan"), dtype=np.float64)
        reproj_export = np.full((0,), float("nan"), dtype=np.float64)

    if t_est_export.shape != (int(n_frames), 3):
        t_est_export = np.full((int(n_frames), 3), float("nan"), dtype=np.float64)

    def _lookup_by_time(base_t: np.ndarray, sample_t: np.ndarray, sample_v: np.ndarray) -> np.ndarray:
        base_t = np.asarray(base_t, dtype=np.float64).reshape(-1)
        sample_t = np.asarray(sample_t, dtype=np.float64).reshape(-1)
        sample_v = np.asarray(sample_v, dtype=np.float64)
        if sample_t.size == 0 or sample_v.size == 0:
            if sample_v.ndim == 1:
                return np.full((base_t.shape[0],), float("nan"), dtype=np.float64)
            return np.full((base_t.shape[0], sample_v.shape[1]), float("nan"), dtype=np.float64)
        lookup = {
            round(float(tt), 10): np.asarray(vv, dtype=np.float64).copy()
            for tt, vv in zip(sample_t.tolist(), sample_v.tolist())
        }
        if sample_v.ndim == 1:
            return np.array([float(lookup.get(round(float(tt), 10), float("nan"))) for tt in base_t], dtype=np.float64)
        return np.stack(
            [
                np.asarray(
                    lookup.get(round(float(tt), 10), np.full((sample_v.shape[1],), float("nan"), dtype=np.float64)),
                    dtype=np.float64,
                )
                for tt in base_t
            ],
            axis=0,
        )

    v_est_cm_export = (
        _lookup_by_time(t_full, t_vel, v_cm_s)
        if use_pnp
        else (_lookup_by_time(t_full, t_vel, v2_cm_s) if use_spherelift else np.full((int(n_frames),), float("nan"), dtype=np.float64))
    )
    v_true_cm_export = _lookup_by_time(t_full, t_vel, v_true_cm_s)
    v_est_px_export = _lookup_by_time(t_full, t_vel_px, v_px_s)
    v_true_px_export = _lookup_by_time(t_full, t_vel_px, v_true_px_s)
    reproj_full = np.full((int(n_frames),), float("nan"), dtype=np.float64)
    if reproj_export.size:
        reproj_full[: min(int(n_frames), int(reproj_export.shape[0]))] = reproj_export[: min(int(n_frames), int(reproj_export.shape[0]))]
    dot_count_full = np.full((int(n_frames),), 0, dtype=np.int32)
    if dot_counts:
        dot_counts_arr = np.asarray(dot_counts, dtype=np.int32).reshape(-1)
        dot_count_full[: min(int(n_frames), int(dot_counts_arr.shape[0]))] = dot_counts_arr[: min(int(n_frames), int(dot_counts_arr.shape[0]))]

    timeseries_csv_path = test_dir / "timeseries.csv"
    with timeseries_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_idx",
                "time_s",
                "rpm_true",
                "rpm_est",
                "rpm_abs_err",
                "rpm_pct_err",
                "axis_true_x",
                "axis_true_y",
                "axis_true_z",
                "axis_est_x",
                "axis_est_y",
                "axis_est_z",
                "axis_err_deg",
                "center_true_u",
                "center_true_v",
                "center_est_u",
                "center_est_v",
                "speed_true_px_s",
                "speed_est_px_s",
                "speed_true_cm_s",
                "speed_est_cm_s",
                "t_true_x_cm",
                "t_true_y_cm",
                "t_true_z_cm",
                "t_est_x_cm",
                "t_est_y_cm",
                "t_est_z_cm",
                "dot_count",
                "reproj_rms_px",
            ]
        )
        for i, t_samp in enumerate(t_full):
            writer.writerow(
                [
                    int(i),
                    float(t_samp),
                    float(rpm_true_main_series[i]),
                    float(rpm_est_export[i]) if i < int(rpm_est_export.shape[0]) else float("nan"),
                    float(abs(rpm_est_export[i] - rpm_true_main_series[i])) if i < int(rpm_est_export.shape[0]) else float("nan"),
                    float(100.0 * abs(rpm_est_export[i] - rpm_true_main_series[i]) / max(1e-12, abs(rpm_true_main_series[i])))
                    if i < int(rpm_est_export.shape[0])
                    else float("nan"),
                    float(axis_true_main_series[i, 0]),
                    float(axis_true_main_series[i, 1]),
                    float(axis_true_main_series[i, 2]),
                    float(axis_est_export[i, 0]) if i < int(axis_est_export.shape[0]) else float("nan"),
                    float(axis_est_export[i, 1]) if i < int(axis_est_export.shape[0]) else float("nan"),
                    float(axis_est_export[i, 2]) if i < int(axis_est_export.shape[0]) else float("nan"),
                    float(_axis_err_deg(axis_est_export[i : i + 1, :], axis_true_main_series[i : i + 1, :])[0])
                    if i < int(axis_est_export.shape[0])
                    else float("nan"),
                    float(ball_center_true_series[i, 0]),
                    float(ball_center_true_series[i, 1]),
                    float(cx_px[i]),
                    float(cy_px[i]),
                    float(v_true_px_export[i]),
                    float(v_est_px_export[i]),
                    float(v_true_cm_export[i]),
                    float(v_est_cm_export[i]),
                    float(tvec_true_series[i, 0]),
                    float(tvec_true_series[i, 1]),
                    float(tvec_true_series[i, 2]),
                    float(t_est_export[i, 0]),
                    float(t_est_export[i, 1]),
                    float(t_est_export[i, 2]),
                    int(dot_count_full[i]),
                    float(reproj_full[i]),
                ]
            )

    # Robustness + timing stats (does not use ground-truth RPM/axis).
    dot_counts_np = np.array(dot_counts, dtype=np.float64) if dot_counts else np.array([], dtype=np.float64)
    dot_count_med = float(np.median(dot_counts_np)) if dot_counts_np.size else float("nan")
    dot_count_p95 = float(np.percentile(dot_counts_np, 95.0)) if dot_counts_np.size else float("nan")
    dot_count_min = float(np.min(dot_counts_np)) if dot_counts_np.size else float("nan")
    circle_detect_pct = 100.0 * float(len(circles_raw)) / max(1.0, float(len(frame_paths)))

    def _pct_stat(x: Sequence[float], q: float) -> float:
        a = np.array(list(x), dtype=np.float64).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return float("nan")
        return float(np.percentile(a, float(q)))

    reproj_pnp_med = float("nan")
    reproj_pnp_p95 = float("nan")
    if reproj_rms_pnp_px:
        reproj_pnp_med = _pct_stat(reproj_rms_pnp_px, 50.0)
        reproj_pnp_p95 = _pct_stat(reproj_rms_pnp_px, 95.0)

    reproj_sphere_med = float("nan")
    reproj_sphere_p95 = float("nan")
    if reproj_rms_sphere_px:
        reproj_sphere_med = _pct_stat(reproj_rms_sphere_px, 50.0)
        reproj_sphere_p95 = _pct_stat(reproj_rms_sphere_px, 95.0)

    track_resid_unit_med = float("nan")
    track_resid_unit_p95 = float("nan")
    track_resid_px_med = float("nan")
    track_resid_px_p95 = float("nan")
    if rigid_resid_unit_track:
        track_resid_unit_med = _pct_stat(rigid_resid_unit_track, 50.0)
        track_resid_unit_p95 = _pct_stat(rigid_resid_unit_track, 95.0)
        r_med = float(np.median(r_px)) if r_px.size else float("nan")
        if math.isfinite(r_med):
            track_resid_px_med = float(track_resid_unit_med * r_med)
            track_resid_px_p95 = float(track_resid_unit_p95 * r_med)

    tracking_time_s = float(t_circle_s + t_dots_s + t_pose_pnp_s + t_pose_sphere_s + t_pose_track_s)
    fps_est = float(len(frame_paths)) / max(1e-9, float(tracking_time_s)) if tracking_time_s > 0.0 else float("nan")
    circle_ms = 1000.0 * float(t_circle_s) / max(1.0, float(len(frame_paths)))
    dots_ms = 1000.0 * float(t_dots_s) / max(1.0, float(len(frame_paths)))
    pnp_ms = 1000.0 * float(t_pose_pnp_s) / max(1.0, float(len(frame_paths)))
    sphere_ms = 1000.0 * float(t_pose_sphere_s) / max(1.0, float(len(frame_paths)))
    track_ms = 1000.0 * float(t_pose_track_s) / max(1.0, float(max(1, len(frame_paths) - 1)))

    if use_pnp:
        rpm_primary_series = rpm_pnp_main
        axis_primary_err = axis_err_deg_pnp_main
        primary_estimator = "pnp_causal_vec_alpha_beta_hybrid"
    elif use_spherelift:
        rpm_primary_series = rpm_sphere_main
        axis_primary_err = axis_err_deg_sphere_main
        primary_estimator = "spherelift_causal_vec_alpha_beta_hybrid"
    else:
        rpm_primary_series = rpm_track_main
        axis_primary_err = axis_err_deg_track_main
        primary_estimator = "ortho_track_causal_vec_alpha_beta_hybrid"

    summary_csv_path = test_dir / "summary.csv"

    # Save numeric summary
    summary = {
        "omega_filter_kind": str(spin_meta.get("filter_kind", "causal_vec_alpha_beta_hybrid")),
        "omega_filter_frames": int(spin_meta.get("history_frames_max", 12)),
        "omega_filter_target_cumulative_deg": float(spin_meta.get("target_cumulative_deg", 12.0)),
        "velocity_filter_kind": "causal_cv_kalman",
        "velocity_init_samples": int(speed_init_samples),
        "omega_alpha": float(kf_info.get("alpha", float("nan"))),
        "omega_beta": float(kf_info.get("beta", float("nan"))),
        "omega_gated_pct": float(kf_info.get("gated_pct", float("nan"))),
        "omega_sigma_mean": float(kf_info.get("sigma_mean", float("nan"))),
        "pose_method": str(pose_method),
        "dot_detection_mode": str(dot_detection_mode),
        "primary_estimator": str(primary_estimator),
        "rpm_primary_latest": float(rpm_primary_series[-1]) if rpm_primary_series.size else float("nan"),
        "axis_error_latest_deg": float(axis_primary_err[-1]) if axis_primary_err.size else float("nan"),
        "circle_detect_pct": float(circle_detect_pct),
        "dot_count_median": float(dot_count_med),
        "dot_count_p95": float(dot_count_p95),
        "dot_count_min": float(dot_count_min),
        "reproj_rms_px_median_pnp": float(reproj_pnp_med),
        "reproj_rms_px_p95_pnp": float(reproj_pnp_p95),
        "reproj_rms_px_median_spherelift": float(reproj_sphere_med),
        "reproj_rms_px_p95_spherelift": float(reproj_sphere_p95),
        "rigid_resid_unit_median_ortho_track": float(track_resid_unit_med),
        "rigid_resid_unit_p95_ortho_track": float(track_resid_unit_p95),
        "rigid_resid_px_median_ortho_track": float(track_resid_px_med),
        "rigid_resid_px_p95_ortho_track": float(track_resid_px_p95),
        "timing_total_tracking_s": float(tracking_time_s),
        "timing_fps_est": float(fps_est),
        "timing_circle_ms_per_frame": float(circle_ms),
        "timing_dots_ms_per_frame": float(dots_ms),
        "timing_pose_pnp_ms_per_frame": float(pnp_ms),
        "timing_pose_spherelift_ms_per_frame": float(sphere_ms),
        "timing_pose_ortho_track_ms_per_frame": float(track_ms),
        "rpm_true_mean": float(np.mean(rpm_true_main_series)) if rpm_true_main_series is not None else float(rpm_true),
        "rpm_mean_pnp_framewise": float(np.mean(rpm_pnp_raw)) if rpm_pnp_raw.size else float("nan"),
        "rpm_mean_pnp": float(np.mean(rpm_pnp_main)) if rpm_pnp_main.size else float("nan"),
        "rpm_mean_spherelift_framewise": float(np.mean(rpm_sphere_raw)) if rpm_sphere_raw.size else float("nan"),
        "rpm_mean_spherelift": float(np.mean(rpm_sphere_main)) if rpm_sphere_main.size else float("nan"),
        "rpm_mean_ortho_track_framewise": float(np.mean(rpm_track_raw)) if rpm_track_raw.size else float("nan"),
        "rpm_mean_ortho_track": float(np.mean(rpm_track_main)) if rpm_track_main.size else float("nan"),
        "rpm_max_pct_err_pnp_framewise": float(np.max(rpm_err_pct_pnp_raw)) if rpm_err_pct_pnp_raw.size else float("nan"),
        "rpm_max_pct_err_pnp": float(np.max(rpm_err_pct_pnp_main)) if rpm_err_pct_pnp_main.size else float("nan"),
        "rpm_max_pct_err_spherelift_framewise": float(np.max(rpm_err_pct_sphere_raw))
        if rpm_err_pct_sphere_raw.size
        else float("nan"),
        "rpm_max_pct_err_spherelift": float(np.max(rpm_err_pct_sphere_main)) if rpm_err_pct_sphere_main.size else float("nan"),
        "rpm_max_pct_err_ortho_track_framewise": float(np.max(rpm_err_pct_track_raw))
        if rpm_err_pct_track_raw.size
        else float("nan"),
        "rpm_max_pct_err_ortho_track": float(np.max(rpm_err_pct_track_main)) if rpm_err_pct_track_main.size else float("nan"),
        "axis_max_deg_err_pnp_framewise": float(np.max(axis_err_deg_pnp_raw))
        if axis_err_deg_pnp_raw.size
        else float("nan"),
        "axis_max_deg_err_pnp": float(np.max(axis_err_deg_pnp_main)) if axis_err_deg_pnp_main.size else float("nan"),
        "axis_max_deg_err_spherelift_framewise": float(np.max(axis_err_deg_sphere_raw))
        if axis_err_deg_sphere_raw.size
        else float("nan"),
        "axis_max_deg_err_spherelift": float(np.max(axis_err_deg_sphere_main))
        if axis_err_deg_sphere_main.size
        else float("nan"),
        "axis_max_deg_err_ortho_track_framewise": float(np.max(axis_err_deg_track_raw))
        if axis_err_deg_track_raw.size
        else float("nan"),
        "axis_max_deg_err_ortho_track": float(np.max(axis_err_deg_track_main)) if axis_err_deg_track_main.size else float("nan"),
        "axis_max_pct_err_pnp_framewise": float(np.max(axis_err_pct_pnp_raw))
        if axis_err_pct_pnp_raw.size
        else float("nan"),
        "axis_max_pct_err_pnp": float(np.max(axis_err_pct_pnp_main)) if axis_err_pct_pnp_main.size else float("nan"),
        "axis_max_pct_err_spherelift_framewise": float(np.max(axis_err_pct_sphere_raw))
        if axis_err_pct_sphere_raw.size
        else float("nan"),
        "axis_max_pct_err_spherelift": float(np.max(axis_err_pct_sphere_main))
        if axis_err_pct_sphere_main.size
        else float("nan"),
        "axis_max_pct_err_ortho_track_framewise": float(np.max(axis_err_pct_track_raw))
        if axis_err_pct_track_raw.size
        else float("nan"),
        "axis_max_pct_err_ortho_track": float(np.max(axis_err_pct_track_main)) if axis_err_pct_track_main.size else float("nan"),
        "tvec_max_abs_err_pnp_cm": float(np.max(tvec_err_pnp_cm)) if tvec_err_pnp_cm.size else float("nan"),
        "tvec_max_abs_err_spherelift_cm": float(np.max(tvec_err_sphere_cm)) if tvec_err_sphere_cm.size else float("nan"),
        "center_max_abs_err_px": float(np.max(np.maximum(cx_err_abs, cy_err_abs))),
        "speed_true_max_cm_s": float(np.max(v_true_cm_s)) if v_true_cm_s.size else float("nan"),
        "speed_max_px_s": float(np.max(v_px_s)) if v_px_s.size else float("nan"),
        "speed_max_cm_s": float(np.max(v_cm_s)) if v_cm_s.size else float("nan"),
        "speed_max_abs_err_cm_s": float(np.max(v_err_abs)) if v_err_abs.size else float("nan"),
        "speed_mean_abs_err_cm_s": float(np.mean(v_err_abs)) if v_err_abs.size else float("nan"),
        "speed_max_pct_err": float(np.max(v_pct)) if v_pct.size else float("nan"),
        "speed_max_cm_s_spherelift": float(np.max(v2_cm_s)) if v2_cm_s.size else float("nan"),
        "timeseries_csv": str(timeseries_csv_path.name),
        "summary_csv": str(summary_csv_path.name),
    }
    (test_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(list(summary.keys()))
        writer.writerow([summary[k] for k in summary.keys()])
    return summary


def required_dots_for_min_visible(min_visible: int) -> int:
    """Minimum dot count to guarantee >=min_visible on the visible hemisphere.

    Reason (orthographic / far-field): the visible set is a hemisphere. Any hemisphere and its opposite
    partition the sphere, so guaranteeing at least M in *every* hemisphere implies total N >= 2M.

    Note (finite-distance / perspective): the strictly-visible region is a *spherical cap* slightly smaller
    than a hemisphere. In that case, N >= 2M is only a lower bound; in practice you add redundancy (default: 42).
    This script supports 12 (icosahedron vertices) and larger N (Fibonacci lattice), typically giving ~half the
    dots visible in every frame, providing redundancy beyond the minimum required by PnP (4 points).
    """
    if min_visible <= 0:
        return 0
    return 2 * int(min_visible)


def _rand_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation (SO(3)) via random unit quaternion."""
    u1 = float(rng.random())
    u2 = float(rng.random())
    u3 = float(rng.random())
    q1 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    q2 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    q3 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    q4 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    x, y, z, w = q1, q2, q3, q4
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def marker_visibility_stats(
    dot_layout: Sequence[DotSpec],
    cam: CameraSpec,
    ball: BallSpec,
    *,
    rim_ratio: float = 0.90,
    min_visible: int = 4,
    n_samples: int = 5000,
    seed: int = 0,
) -> Dict[str, float]:
    """Estimate probability of dropping below `min_visible` usable dots.

    We model "usable" dots as:
    1) on the visible hemisphere (surface faces camera), AND
    2) not too close to the silhouette rim in pixels (||uv-c||/r <= rim_ratio).
    """
    rim = float(rim_ratio)
    if not (0.0 < rim <= 1.0):
        raise ValueError("rim_ratio must be in (0,1].")
    if int(n_samples) < 100:
        raise ValueError("n_samples must be >= 100 for a meaningful estimate.")

    K = camera_matrix(cam)
    z_cm = solve_camera_distance_cm(ball.radius_cm, cam.focal_px, float(ball.radius_px))
    t_cm = translation_for_image_center(cam, z_cm=z_cm, ball_center_px=ball.center_px).reshape(3)
    cx, cy = float(ball.center_px[0]), float(ball.center_px[1])
    r_px = float(ball.radius_px)

    pts_ball = np.array([d.pos_cm for d in dot_layout], dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(int(seed))
    counts = np.zeros((int(n_samples),), dtype=np.int32)
    for i in range(int(n_samples)):
        R_cb = _rand_rotation_matrix(rng)
        p_rel = (R_cb @ pts_ball.T).T  # (N,3)
        P_cam = p_rel + t_cm[None, :]
        n_cam = p_rel / np.maximum(1e-12, np.linalg.norm(p_rel, axis=1))[:, None]
        facing = (np.sum(n_cam * (-P_cam), axis=1) > 0.0)
        if not np.any(facing):
            counts[i] = 0
            continue
        uv = project_points(P_cam[facing, :], K)
        ratio = np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) / max(1e-9, r_px)
        counts[i] = int(np.sum(ratio <= rim))

    fail = counts < int(min_visible)
    return {
        "n_samples": float(int(n_samples)),
        "min_visible": float(int(min_visible)),
        "rim_ratio": float(rim),
        "p_fail": float(np.mean(fail)),
        "count_min": float(np.min(counts)),
        "count_p5": float(np.percentile(counts, 5.0)),
        "count_median": float(np.median(counts)),
        "count_p95": float(np.percentile(counts, 95.0)),
    }


def parse_axis(text: str) -> Tuple[float, float, float]:
    """Parse and normalise a comma-separated spin axis."""
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Axis must be 'x,y,z'.")
    v = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    v = _unit(v)
    return float(v[0]), float(v[1]), float(v[2])


def parse_vec3(text: str) -> Tuple[float, float, float]:
    """Parse a comma-separated 3-vector without normalising it."""
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Vector must be 'x,y,z'.")
    return float(parts[0]), float(parts[1]), float(parts[2])


def main() -> int:
    """Command-line entry point for rendering and tracking synthetic cases."""
    ap = argparse.ArgumentParser(description="Generate + validate synthetic 3D spinning snooker ball tests.")
    ap.add_argument("--out", default=str(Path(__file__).with_suffix("").parent / "out"), help="Output root folder")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=3.0, help="Seconds per test")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--focal", type=float, default=8000.0, help="Focal length in pixels (higher => more orthographic)")
    ap.add_argument("--ball-radius-px", type=int, default=500)
    ap.add_argument("--ball-radius-cm", type=float, default=2.625)
    ap.add_argument("--dot-radius-cm", type=float, default=0.12)
    ap.add_argument(
        "--num-dots",
        type=int,
        default=42,
        help="Number of dots on the ball (4-42). 42 is the maximum supported by the robust distinct-colour palette.",
    )
    ap.add_argument("--dot-tol", type=int, default=10, help="Per-channel BGR tolerance for dot detection.")
    ap.add_argument(
        "--dot-detection-mode",
        choices=["bgr_threshold", "blob_assign", "blob", "geom_assign"],
        default="geom_assign",
        help="Dot correspondence mode. 'geom_assign' is the default for geometry-first PnP tracking.",
    )
    ap.add_argument(
        "--pose-method",
        choices=["pnp", "spherelift", "ortho_track"],
        default="pnp",
        help=(
            "Pose method for spin-rate/axis results. "
            "'pnp' is usually best on clean synthetic frames; 'ortho_track' is intended for ID-free phone footage."
        ),
    )
    ap.add_argument(
        "--pnp-max-rim-ratio",
        type=float,
        default=0.90,
        help="Reject dot detections with ||p-c||/r > this ratio for PnP (reduces rim/clipping bias).",
    )
    ap.add_argument(
        "--spherelift-min-view-cos",
        type=float,
        default=0.35,
        help="Sphere-lift: reject dots close to the horizon with cos(view) < this threshold.",
    )
    ap.add_argument("--supersample", type=int, default=2, help="Render base shading at Nx resolution then downsample")
    ap.add_argument("--no-video", action="store_true", help="Disable preview video writing")
    ap.add_argument(
        "--preview-fps",
        type=float,
        default=0.0,
        help="Preview video FPS (0 => match --fps; lower values downsample frames to keep duration the same).",
    )
    ap.add_argument(
        "--overlay-fps",
        type=float,
        default=0.0,
        help="Overlay video FPS (0 => match --fps; lower values downsample frames to keep duration the same).",
    )
    ap.add_argument(
        "--velocity-window-s",
        type=float,
        default=1.0,
        help="Causal velocity-derivative support window in seconds (spin smoothing is fixed to the causal vector Kalman filter).",
    )
    ap.add_argument("--max-pct-error", type=float, default=0.5, help="Pass threshold for RPM percent error")
    ap.add_argument(
        "--marker-analysis",
        action="store_true",
        help="Run marker visibility simulation (rim cutoff + visibility model) and exit.",
    )
    ap.add_argument("--marker-analysis-samples", type=int, default=5000, help="Random orientations for marker simulation.")
    ap.add_argument("--marker-analysis-min-visible", type=int, default=4, help="Minimum usable dots required (PnP=4).")
    ap.add_argument("--name", default="custom_test", help="Output subfolder name for --axis/--rpm single test")
    ap.add_argument("--axis", type=parse_axis, default=None, help="Single-test spin axis as 'x,y,z' (unit-length)")
    ap.add_argument("--rpm", type=float, default=None, help="Single-test RPM (>0)")
    ap.add_argument("--velocity", type=parse_vec3, default=(0.0, 0.0, 0.0), help="Ball velocity in m/s as 'vx,vy,vz'.")
    args = ap.parse_args()

    base_settings = settings_helpers.normalize_runtime_settings(
        {
            "preset_name": str(args.name),
            "session_name": str(args.name),
            "mode": "constant",
            "fps": float(args.fps),
            "duration_s": float(args.duration),
            "camera": {
                "width_px": int(args.width),
                "height_px": int(args.height),
                "focal_px": float(args.focal),
            },
            "ball": {
                "radius_px": int(args.ball_radius_px),
                "radius_cm": float(args.ball_radius_cm),
                "dot_radius_cm": float(args.dot_radius_cm),
                "num_dots": int(args.num_dots),
                "supersample": int(args.supersample),
            },
            "spin": {
                "axis_cam": list(args.axis) if args.axis is not None else [1.0, 0.0, 0.0],
                "rpm": float(args.rpm) if args.rpm is not None else 35.0,
            },
            "motion": {
                "position0_xy_m": [0.0, 0.0],
                "velocity_m_s": list(args.velocity),
                "gravity_m_s2": [0.0, 0.0, 0.0],
            },
            "estimators": {
                "velocity_window_s": float(args.velocity_window_s),
            },
            "tracking": {
                "pose_method": str(args.pose_method),
                "dot_detection_mode": str(args.dot_detection_mode),
                "dot_tol": int(args.dot_tol),
                "pnp_max_rim_ratio": float(args.pnp_max_rim_ratio),
                "spherelift_min_view_cos": float(args.spherelift_min_view_cos),
            },
            "record": {
                "output_root": str(Path(args.out).resolve()),
                "save_preview_video": not bool(args.no_video),
            },
        },
        default_output_root=Path(args.out).resolve(),
    )

    out_root = Path(base_settings["record"]["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)

    cam = CameraSpec(
        width_px=int(base_settings["camera"]["width_px"]),
        height_px=int(base_settings["camera"]["height_px"]),
        focal_px=float(base_settings["camera"]["focal_px"]),
        principal_cx=float(base_settings["camera"]["width_px"]) / 2.0,
        principal_cy=float(base_settings["camera"]["height_px"]) / 2.0,
    )
    ball = BallSpec(
        radius_cm=float(base_settings["ball"]["radius_cm"]),
        radius_px=int(base_settings["ball"]["radius_px"]),
        center_px=(float(cam.principal_cx) + 160.0, float(cam.principal_cy) - 60.0),
        base_bgr=(235, 235, 228),
    )

    if bool(args.marker_analysis):
        out_dir = out_root / "marker_analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        rim = float(args.pnp_max_rim_ratio)
        min_vis = int(args.marker_analysis_min_visible)
        n_samp = int(args.marker_analysis_samples)
        results = []
        for n in range(4, 43):
            layout = build_dot_layout(radius_cm=ball.radius_cm, num_dots=int(n))
            stats = marker_visibility_stats(
                layout,
                cam,
                ball,
                rim_ratio=float(rim),
                min_visible=int(min_vis),
                n_samples=int(n_samp),
                seed=0,
            )
            stats["num_dots"] = float(int(n))
            results.append(stats)
        (out_dir / "marker_visibility_stats.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        n_list = np.array([int(r["num_dots"]) for r in results], dtype=np.int32)
        p_fail = np.array([float(r["p_fail"]) for r in results], dtype=np.float64)
        c_min = np.array([float(r["count_min"]) for r in results], dtype=np.float64)
        c_p5 = np.array([float(r["count_p5"]) for r in results], dtype=np.float64)

        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        ax[0].plot(n_list, p_fail * 100.0, linewidth=1.8)
        ax[0].set_ylabel("Fail rate (%)")
        ax[0].grid(True, alpha=0.3)
        ax[0].set_title(f"P(<{min_vis} usable dots) with rim_ratio={rim:.2f} (samples={n_samp})")

        ax[1].plot(n_list, c_min, label="min", linewidth=1.6)
        ax[1].plot(n_list, c_p5, label="p5", linewidth=1.6)
        ax[1].axhline(float(min_vis), color="k", linestyle="--", linewidth=1.2, label="min_visible")
        ax[1].set_xlabel("Total dots on ball (N)")
        ax[1].set_ylabel("Usable dots count")
        ax[1].grid(True, alpha=0.3)
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(str(out_dir / "marker_visibility_plot.png"), dpi=200)
        plt.close(fig)

        ok = np.where((p_fail <= 0.0) & (c_min >= float(min_vis)))[0]
        if ok.size:
            rec = int(n_list[int(ok[0])])
            print(f"Marker simulation: recommended N={rec} (no failures observed; min>= {min_vis}).")
        else:
            print(f"Marker simulation: no N<=42 achieved 0 observed failures for min_visible={min_vis} at rim_ratio={rim:.2f}.")
        print(f"Wrote: {out_dir / 'marker_visibility_stats.json'}")
        print(f"Wrote: {out_dir / 'marker_visibility_plot.png'}")
        return 0

    dot_layout = build_dot_layout(radius_cm=ball.radius_cm, num_dots=int(base_settings["ball"]["num_dots"]))

    if (args.axis is None) != (args.rpm is None):
        raise SystemExit("Provide both --axis and --rpm for a single custom test.")

    if args.axis is not None:
        rpm_val = float(args.rpm)
        if not (math.isfinite(rpm_val) and rpm_val > 0.0):
            raise SystemExit("--rpm must be finite and > 0.")
        tests = [(str(args.name), args.axis, rpm_val)]
    else:
        tests = [
            ("test_01_axis_z_rpm_25", (0.0, 0.0, 1.0), 25.0),
            ("test_02_axis_x_rpm_50", (1.0, 0.0, 0.0), 50.0),
            ("test_03_axis_y_rpm_100", (0.0, 1.0, 0.0), 100.0),
            ("test_04_axis_diag_rpm_250", _unit(np.array([1.0, 1.0, 1.0])).tolist(), 250.0),
            ("test_05_axis_mixed_rpm_500", _unit(np.array([1.0, -2.0, 0.5])).tolist(), 500.0),
        ]

    print("Dot visibility math:")
    print(f"- PnP needs >=4 visible dots per frame.")
    print(f"- Lower bound for guaranteeing 4 visible in every hemisphere: {required_dots_for_min_visible(4)} (N >= 2M).")
    print(f"- Using {len(dot_layout)} dots (even distribution) => typically ~half visible every frame for redundancy.")

    summaries = {}
    for name, axis, rpm in tests:
        test_dir = out_root / name
        spin = SpinSpec(axis_cam=(float(axis[0]), float(axis[1]), float(axis[2])), rpm=float(rpm))
        gen = generate_sequence(
            out_dir=test_dir,
            cam=cam,
            ball=ball,
            spin=spin,
            fps=float(base_settings["fps"]),
            duration_s=float(base_settings["duration_s"]),
            dot_radius_cm=float(base_settings["ball"]["dot_radius_cm"]),
            dot_layout=dot_layout,
            supersample=int(base_settings["ball"]["supersample"]),
            write_video=bool(base_settings["record"]["save_preview_video"]),
            video_fps=float(args.preview_fps),
            velocity_m_s=base_settings["motion"]["velocity_m_s"],
        )
        vis = gen["visible_counts"]
        print(f"{name}: frames={len(vis)}, visible_dots_min={min(vis)}, max={max(vis)}")

        gt_rows = gen["gt_rows"]
        tvec_true_series = np.array(
            [[row["tvec_x_true"], row["tvec_y_true"], row["tvec_z_true"]] for row in gt_rows],
            dtype=np.float64,
        )
        center_true_series = np.array(
            [[row["center_u_true"], row["center_v_true"]] for row in gt_rows],
            dtype=np.float64,
        )

        summary = run_tracking_and_plots(
            test_dir=test_dir,
            dot_layout=dot_layout,
            cam=cam,
            ball=ball,
            fps=float(base_settings["fps"]),
            rpm_true=float(rpm),
            axis_true=np.array(axis, dtype=np.float64),
            pose_method=str(base_settings["tracking"]["pose_method"]),
            omega_inst_window_s=0.0,
            omega_smooth_window_s=float(base_settings["estimators"]["velocity_window_s"]),
            dot_detection_mode=str(base_settings["tracking"]["dot_detection_mode"]),
            dot_tol=int(base_settings["tracking"]["dot_tol"]),
            pnp_max_rim_ratio=float(base_settings["tracking"]["pnp_max_rim_ratio"]),
            spherelift_min_view_cos=float(base_settings["tracking"]["spherelift_min_view_cos"]),
            overlay_fps=float(args.overlay_fps),
            tvec_true_per_frame=tvec_true_series,
            ball_center_true_px_per_frame=center_true_series,
        )
        summaries[name] = summary
        method = str(base_settings["tracking"]["pose_method"]).strip().lower()
        if method == "pnp":
            print(
                "  max RPM %err (PnP, causal filter):"
                f" filtered={summary['rpm_max_pct_err_pnp']:.4f}%"
            )
            print(
                "  max axis err (deg) (PnP, causal filter):"
                f" filtered={summary['axis_max_deg_err_pnp']:.6f}"
            )
            if summary["rpm_max_pct_err_pnp"] > float(args.max_pct_error):
                raise SystemExit(
                    f"FAILED {name}: RPM percent error exceeds {float(args.max_pct_error)}% (see {test_dir / 'plots'})."
                )
        elif method == "spherelift":
            print(
                "  max RPM %err (Sphere-lift, causal filter):"
                f" filtered={summary['rpm_max_pct_err_spherelift']:.4f}%"
            )
            print(
                "  max axis err (deg) (Sphere-lift, causal filter):"
                f" filtered={summary['axis_max_deg_err_spherelift']:.6f}"
            )
            if summary["rpm_max_pct_err_spherelift"] > float(args.max_pct_error):
                raise SystemExit(
                    f"FAILED {name}: RPM percent error exceeds {float(args.max_pct_error)}% (see {test_dir / 'plots'})."
                )
        else:
            print(
                "  max RPM %err (Ortho-track, causal filter):"
                f" filtered={summary['rpm_max_pct_err_ortho_track']:.4f}%"
            )
            print(
                "  max axis err (deg) (Ortho-track, causal filter):"
                f" filtered={summary['axis_max_deg_err_ortho_track']:.6f}"
            )
            if summary["rpm_max_pct_err_ortho_track"] > float(args.max_pct_error):
                raise SystemExit(
                    f"FAILED {name}: RPM percent error exceeds {float(args.max_pct_error)}% (see {test_dir / 'plots'})."
                )

    (out_root / "all_summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Wrote: {out_root / 'all_summaries.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
