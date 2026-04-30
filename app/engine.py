"""
Core real-time app engine for synthetic rendering, tracking, and parameter estimation.

This module connects the Tkinter UI to the synthetic ball pipeline. It
normalises presets, renders ground-truth frames, runs ball/dot detection and
PnP pose recovery, computes spin/velocity/trajectory estimates, and records
videos, CSV tables, plots, and JSON summaries when recording is enabled.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
SYNTH_DIR = PROJECT_ROOT / "synthetic"

if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

import generate_synthetic_3d as synth  # noqa: E402
import render_session_helpers as render_helpers  # noqa: E402
import shared_settings as settings_helpers  # noqa: E402
import simulation_core as simcore  # noqa: E402

try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except Exception:
    _linear_sum_assignment = None


TruthFrame = simcore.TruthFrame
BaseSimulator = simcore.BaseSimulator
_open_video_writer = render_helpers.open_video_writer
_draw_cross = render_helpers.draw_cross
_draw_axis_indicator = render_helpers.draw_axis_indicator_2d
_draw_frame_axes_legend = render_helpers.draw_frame_axes_legend


DEFAULT_PRESET_NAME = settings_helpers.DEFAULT_PRESET_NAME
PRESETS_PATH = HERE / "presets.json"
DEFAULT_OUTPUT_ROOT = HERE / "out"
_deep_merge = settings_helpers.deep_merge
_ensure_parent = settings_helpers.ensure_parent
_clone_settings = settings_helpers.clone_settings
_parse_vec3 = settings_helpers.parse_vec3


def _fmt_vec(v: np.ndarray) -> str:
    """Format a 3-vector for compact overlay text."""
    a = np.asarray(v, dtype=np.float64).reshape(3)
    return f"[{a[0]:+.3f}, {a[1]:+.3f}, {a[2]:+.3f}]"


_safe_float = settings_helpers.safe_float
_safe_int = settings_helpers.safe_int
_flatten_dict = settings_helpers.flatten_dict
BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = settings_helpers.make_builtin_presets(DEFAULT_OUTPUT_ROOT)


def load_presets() -> Dict[str, Dict[str, Any]]:
    """Load saved presets and merge them with built-in defaults."""
    return settings_helpers.load_presets(PRESETS_PATH, BUILTIN_PRESETS)


def save_presets(presets: Dict[str, Dict[str, Any]]) -> None:
    """Persist the current preset dictionary to ``presets.json``."""
    settings_helpers.save_presets(PRESETS_PATH, presets)


def reset_builtin_presets() -> Dict[str, Dict[str, Any]]:
    """Overwrite saved presets with the built-in preset set."""
    return settings_helpers.reset_builtin_presets(PRESETS_PATH, BUILTIN_PRESETS)


def get_preset(name: str, presets: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Return a fully merged preset, falling back to the default if needed."""
    return settings_helpers.get_preset(
        name,
        presets=presets,
        presets_path=PRESETS_PATH,
        builtin_presets=BUILTIN_PRESETS,
        default_preset_name=DEFAULT_PRESET_NAME,
    )


def _axis_from_omega_vec(omega_vec: np.ndarray) -> np.ndarray:
    """Convert angular-velocity vectors into unit spin-axis vectors."""
    z = np.asarray(omega_vec, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float64)
    mags = np.linalg.norm(z, axis=1)
    out = np.zeros_like(z)
    valid = mags > 1e-12
    out[valid] = z[valid] / mags[valid, None]
    return out


def _rpm_from_omega_mag(omega_mag: np.ndarray) -> np.ndarray:
    """Convert angular speed from rad/s to revolutions per minute."""
    return np.asarray(omega_mag, dtype=np.float64) * 60.0 / (2.0 * math.pi)


def _compute_spin_series(rotations: Sequence[np.ndarray], fps: float, settings: Dict[str, Any]) -> Dict[str, np.ndarray | Dict[str, float]]:
    """Compute causal spin-rate and spin-axis time series from estimated poses."""
    _ = settings
    return synth.compute_spin_series_causal(rotations, float(fps))


def _speed_from_positions(
    pos_m: np.ndarray,
    dt: float,
    fit_window: int = 5,
    reproj_rms_px: Optional[np.ndarray] = None,
    dot_counts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate speed from tracked 3D positions using the shared causal filter."""
    p = np.asarray(pos_m, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 1:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    init_samples = max(2, int(fit_window))
    series = synth.compute_speed_series_causal(
        p,
        float(dt),
        init_samples=init_samples,
        reproj_rms_px=reproj_rms_px,
        dot_counts=dot_counts,
        quality_reproj_ref_px=0.02,
        quality_reproj_pow=6.0,
        quality_dot_pow=3.0,
    )
    return np.asarray(series["t"], dtype=np.float64), np.asarray(series["speed"], dtype=np.float64)


def _set_equal_3d_axes(ax: Any, points_xyz: np.ndarray) -> None:
    """Set equal visual scale on all 3D axes so trajectories are not distorted."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 3:
        return
    mins = np.min(pts, axis=0)
    maxs = np.max(pts, axis=0)
    center = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    span = max(span, 1e-3)
    half = 0.55 * span
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass


def _limits_with_pad(values: np.ndarray, *, frac: float = 0.05, min_pad: float = 1.0) -> Tuple[float, float]:
    """Return finite plotting limits with a small margin."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -1.0, 1.0
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = max(hi - lo, float(min_pad))
    pad = max(float(min_pad), span * float(frac))
    return lo - pad, hi + pad


def _archive_legacy_export_artifacts(session_dir: Path) -> List[str]:
    """Move old export artefacts into ``legacy_export`` before rewriting outputs."""
    moved: List[str] = []
    legacy_dir = session_dir / "legacy_export"
    for name in ["overlay.mp4", "summary.json", "plots"]:
        src = session_dir / name
        if not src.exists():
            continue
        legacy_dir.mkdir(parents=True, exist_ok=True)
        dst = legacy_dir / name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst, ignore_errors=True)
            else:
                dst.unlink(missing_ok=True)
        shutil.move(str(src), str(dst))
        moved.append(name)
    if moved:
        manifest = {
            "migrated_at": datetime.now().isoformat(timespec="seconds"),
            "moved_legacy_artifacts": moved,
        }
        (legacy_dir / "cleanup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return moved


def _load_json_dict(path: Path) -> Dict[str, Any]:
    """Load a JSON file and enforce dictionary-shaped content."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return data


def _build_app_dot_layout(radius_cm: float, num_dots: int) -> List[synth.DotSpec]:
    """Build the marker-dot layout used by the app, including small-dot edge cases."""
    n = int(num_dots)
    if n <= 0:
        return []
    if n >= 4:
        return synth.build_dot_layout(radius_cm=radius_cm, num_dots=n)
    dirs = synth._fibonacci_unit_points(n)
    R0 = synth._rodrigues(np.array([1.0, 0.0, 0.0], dtype=np.float64), math.radians(12.0))
    dirs = (R0 @ dirs.T).T
    colors = synth.distinct_bgr_colors(n)
    dots: List[synth.DotSpec] = []
    for i in range(n):
        pos = (dirs[i] * float(radius_cm)).astype(np.float64)
        dots.append(
            synth.DotSpec(
                dot_id=f"dot_{i:02d}",
                pos_cm=(float(pos[0]), float(pos[1]), float(pos[2])),
                bgr=colors[i],
            )
        )
    return dots


def _render_dynamic_ball_base(
    cam: synth.CameraSpec,
    center_px: Tuple[float, float],
    radius_px: float,
    base_bgr: Tuple[int, int, int],
    supersample: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render the shaded ball disc used as the background for marker dots."""
    ss = max(1, int(supersample))
    h = int(cam.height_px) * ss
    w = int(cam.width_px) * ss
    cx = float(center_px[0]) * ss
    cy = float(center_px[1]) * ss
    radius_px = max(2.0, float(radius_px) * ss)

    img = np.full((h, w, 3), 18, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    x1 = max(0, int(math.floor(cx - radius_px - 2.0)))
    x2 = min(w, int(math.ceil(cx + radius_px + 3.0)))
    y1 = max(0, int(math.floor(cy - radius_px - 2.0)))
    y2 = min(h, int(math.ceil(cy + radius_px + 3.0)))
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
    inside = rr2 <= (radius_px * radius_px)
    if not np.any(inside):
        if ss == 1:
            return img, mask
        return (
            cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
            cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
        )

    z = np.zeros_like(x)
    z[inside] = np.sqrt(np.maximum(0.0, radius_px * radius_px - rr2[inside]))
    n = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.float64)
    n[inside, 0] = x[inside] / radius_px
    n[inside, 1] = y[inside] / radius_px
    n[inside, 2] = z[inside] / radius_px

    light = synth._unit(np.array([-0.35, -0.25, 0.90], dtype=np.float64))
    view = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    half = synth._unit(light + view)
    ndotl = np.clip((n @ light).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    ndoth = np.clip((n @ half).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    shade = np.clip(0.35 + 0.65 * ndotl + 0.20 * (ndoth**50.0), 0.0, 1.0)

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


def _nominal_ball(settings: Dict[str, Any], cam: synth.CameraSpec) -> synth.BallSpec:
    """Construct a nominal ball specification from app settings."""
    ball = settings["ball"]
    return synth.BallSpec(
        radius_cm=float(ball["radius_cm"]),
        radius_px=int(ball["radius_px"]),
        center_px=(float(cam.principal_cx), float(cam.principal_cy)),
        base_bgr=tuple(int(v) for v in ball["base_bgr"]),
    )


def _reprojection_rms(R_cb: np.ndarray, t_cm: np.ndarray, dots: Dict[str, Tuple[float, float]], dot_layout: Sequence[synth.DotSpec], K: np.ndarray) -> float:
    """Calculate RMS reprojection residual for the current PnP pose."""
    id_to_dot = {d.dot_id: d for d in dot_layout}
    common = [dot_id for dot_id in dots.keys() if dot_id in id_to_dot]
    if len(common) < 3:
        return float("nan")
    obj = np.array([id_to_dot[i].pos_cm for i in common], dtype=np.float64).reshape(-1, 3)
    img = np.array([dots[i] for i in common], dtype=np.float64).reshape(-1, 2)
    pts_cam = (R_cb @ obj.T).T + t_cm.reshape(1, 3)
    uv = synth.project_points(pts_cam, K)
    e = np.linalg.norm(uv - img, axis=1)
    return float(np.sqrt(np.mean(e * e)))


def _draw_text_box(
    img: np.ndarray,
    lines: Sequence[str],
    *,
    origin_xy: Tuple[int, int],
    font_scale: float = 0.56,
    line_gap_px: int = 8,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    border_color: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[int, int, int, int]:
    """Draw a semi-transparent text box for diagnostic overlays."""
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    if not lines:
        return x0, y0, x0, y0
    sizes = [cv2.getTextSize(str(line), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0] for line in lines]
    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    pad_x = 10
    pad_y = 8
    box_w = max(widths) + 2 * pad_x
    line_pitch = max(18, max(heights) + int(line_gap_px))
    box_h = line_pitch * len(lines) + 2 * pad_y
    x1 = max(0, x0 - 6)
    y1 = max(0, y0 - max(heights) - pad_y)
    x2 = min(img.shape[1] - 1, x1 + box_w)
    y2 = min(img.shape[0] - 1, y1 + box_h)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.60, img, 0.40, 0.0, dst=img)
    cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 1, lineType=cv2.LINE_AA)
    for i, line in enumerate(lines):
        y = y1 + pad_y + (i + 1) * line_pitch - int(0.25 * line_pitch)
        cv2.putText(img, str(line), (x1 + pad_x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, lineType=cv2.LINE_AA)
    return x1, y1, x2, y2


@dataclass
class TrackingObservation:
    """Single-frame tracking result passed from detection into plotting/export."""

    circle_success: bool
    pose_success: bool
    circle_raw: Optional[Tuple[float, float, float]]
    circle_used: Optional[Tuple[float, float, float]]
    dots: Dict[str, Tuple[float, float]]
    R_est: np.ndarray
    t_est_cm: np.ndarray
    reproj_rms_px: float
    rigid_resid_unit: float
    status: str


def _build_simulator(settings: Dict[str, Any], cam: synth.CameraSpec, K: np.ndarray) -> BaseSimulator:
    """Create the configured object-motion simulator."""
    return simcore.build_simulator(settings, cam, K)


class LiveTracker:
    """Stateful frame-by-frame tracker for the synthetic ball.

    The tracker detects the ball boundary, detects/assigns visible marker dots,
    estimates pose with PnP, and preserves a short pose history for prediction
    guided dot matching.
    """

    def __init__(self, settings: Dict[str, Any], cam: synth.CameraSpec, dot_layout: Sequence[synth.DotSpec], K: np.ndarray):
        self.settings = settings
        self.cam = cam
        self.dot_layout = dot_layout
        self.K = K
        self.dist = np.zeros((4, 1), dtype=np.float64)
        self.prev_circle_raw: Optional[Tuple[float, float, float]] = None
        self.prev_dots: Optional[Dict[str, Tuple[float, float]]] = None
        self.prev_rvec: Optional[np.ndarray] = None
        self.prev_tvec: Optional[np.ndarray] = None
        self.ref_circles: List[Tuple[float, float, float]] = []
        self.last_R = np.eye(3, dtype=np.float64)
        self.pose_history: List[np.ndarray] = []
        z_cm = synth.solve_camera_distance_cm(
            float(settings["ball"]["radius_cm"]),
            float(settings["camera"]["focal_px"]),
            float(settings["ball"]["radius_px"]),
        )
        self.last_t = synth.translation_for_image_center(cam, z_cm=z_cm, ball_center_px=(cam.principal_cx, cam.principal_cy)).reshape(3)
        self.rot_deg = int(settings["tracking"]["ortho_track_xy_rot_deg"])
        self.ortho_prev_pts = None
        self.ortho_q_prev = np.eye(3, dtype=np.float64)
        self.ortho_r_abs = np.eye(3, dtype=np.float64)

    def _circle_compensation_target(
        self,
        circle_raw: Tuple[float, float, float],
        truth: TruthFrame,
    ) -> Tuple[float, float, float]:
        """Choose the circle used for tracking after optional compensation."""
        mode = str(self.settings["tracking"]["circle_compensate_mode"]).strip().lower()
        if mode == "none":
            return tuple(map(float, circle_raw))
        cx, cy, r = map(float, circle_raw)
        if mode == "truth":
            cx_ref, cy_ref, r_ref = float(truth.center_px[0]), float(truth.center_px[1]), float(truth.radius_px)
        else:
            self.ref_circles.append(circle_raw)
            arr = np.asarray(self.ref_circles, dtype=np.float64)
            cx_ref = float(np.median(arr[:, 0]))
            cy_ref = float(np.median(arr[:, 1]))
            r_ref = float(np.median(arr[:, 2]))
        return float(cx_ref), float(cy_ref), float(r_ref)

    def _remap_dots_to_circle(
        self,
        circle_raw: Tuple[float, float, float],
        dots_raw: Dict[str, Tuple[float, float]],
        circle_used: Tuple[float, float, float],
    ) -> Dict[str, Tuple[float, float]]:
        """Rescale dot centroids if circle compensation changes centre/radius."""
        mode = str(self.settings["tracking"]["circle_compensate_mode"]).strip().lower()
        if mode == "none":
            return dict(dots_raw)
        cx, cy, r = map(float, circle_raw)
        cx_ref, cy_ref, r_ref = map(float, circle_used)
        s = float(r_ref) / max(1e-9, float(r))
        return {
            dot_id: (cx_ref + (float(u) - float(cx)) * s, cy_ref + (float(v) - float(cy)) * s)
            for dot_id, (u, v) in dots_raw.items()
        }

    def _apply_circle_compensation(
        self,
        circle_raw: Tuple[float, float, float],
        dots_raw: Dict[str, Tuple[float, float]],
        truth: TruthFrame,
    ) -> Tuple[Tuple[float, float, float], Dict[str, Tuple[float, float]]]:
        """Apply circle compensation consistently to the circle and dot positions."""
        circle_used = self._circle_compensation_target(circle_raw, truth)
        dots_corr = self._remap_dots_to_circle(circle_raw, dots_raw, circle_used)
        return circle_used, dots_corr

    def _prune_dots_by_rim(
        self,
        circle: Tuple[float, float, float],
        dots: Dict[str, Tuple[float, float]],
    ) -> Dict[str, Tuple[float, float]]:
        """Discard marker detections near the image rim where centroid bias is largest."""
        rim_ratio = float(self.settings["tracking"]["pnp_max_rim_ratio"])
        if rim_ratio >= 1.0 or not dots:
            return dict(dots)
        cx, cy, r = float(circle[0]), float(circle[1]), max(1e-9, float(circle[2]))
        scored = []
        for dot_id, (u, v) in dots.items():
            ratio = math.hypot(float(u) - cx, float(v) - cy) / r
            scored.append((float(ratio), dot_id, float(u), float(v)))
        scored.sort(key=lambda item: item[0])
        keep = [(dot_id, (u, v)) for ratio, dot_id, u, v in scored if ratio <= rim_ratio]
        if len(keep) >= 4:
            return dict(keep)
        if len(scored) >= 4:
            return {dot_id: (u, v) for _, dot_id, u, v in scored[:4]}
        return dict(dots)

    def _build_geom_assign_candidates(
        self,
        frame_bgr: np.ndarray,
        circle: Tuple[float, float, float],
        t_circle_cm: np.ndarray,
    ) -> List[Tuple[str, Dict[str, Tuple[float, float]]]]:
        """Generate candidate dot-ID assignments for geometry-based PnP tracking."""
        cx, cy, r = map(float, circle)
        roi = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        cv2.circle(roi, (int(round(cx)), int(round(cy))), int(round(r * 0.985)), 255, -1)
        x1 = max(0, int(math.floor(cx - r - 6.0)))
        x2 = min(frame_bgr.shape[1], int(math.ceil(cx + r + 7.0)))
        y1 = max(0, int(math.floor(cy - r - 6.0)))
        y2 = min(frame_bgr.shape[0], int(math.ceil(cy + r + 7.0)))
        patch = frame_bgr[y1:y2, x1:x2]
        roi_patch = roi[y1:y2, x1:x2]

        R_pred = synth._predict_next_rotation(self.pose_history)
        guide_radius_now = max(18.0, 0.28 * float(r))
        candidates_patch = synth.build_geom_assign_candidate_sets_patch(
            patch,
            self.dot_layout,
            self.K,
            (cx - x1, cy - y1, r),
            roi_patch,
            R_pred if (R_pred is not None and len(self.pose_history) >= 2) else None,
            np.asarray(t_circle_cm, dtype=np.float64).reshape(3, 1),
            dot_tol=int(self.settings["tracking"]["dot_tol"]),
            guide_radius_px=float(guide_radius_now),
        )

        return [
            (tag, {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()})
            for tag, dots_patch in candidates_patch
        ]

    def _remember_pose(self, R_cb: np.ndarray) -> None:
        """Keep a short pose history for prediction-guided dot assignment."""
        self.pose_history.append(np.asarray(R_cb, dtype=np.float64).copy())
        if len(self.pose_history) > 3:
            self.pose_history = self.pose_history[-3:]

    def _detect_dots(
        self,
        frame_bgr: np.ndarray,
        circle: Tuple[float, float, float],
    ) -> Dict[str, Tuple[float, float]]:
        """Detect visible dot centroids inside the current ball region."""
        tracking = self.settings["tracking"]
        mode = str(tracking["dot_detection_mode"]).strip().lower()
        cx, cy, r = float(circle[0]), float(circle[1]), float(circle[2])
        roi = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        cv2.circle(roi, (int(round(cx)), int(round(cy))), int(round(r * 0.985)), 255, -1)

        guide = None
        guide_radius = float(tracking.get("dot_track_radius_px", 0.0))
        if mode != "blob" and guide_radius > 1.0 and self.prev_circle_raw is not None and self.prev_dots:
            cxp, cyp, rp = map(float, self.prev_circle_raw)
            scale = float(r) / max(1e-9, float(rp))
            guide = {}
            for dot_id, (u_prev, v_prev) in self.prev_dots.items():
                guide[dot_id] = (float(cx) + (float(u_prev) - cxp) * scale, float(cy) + (float(v_prev) - cyp) * scale)

        x1 = max(0, int(math.floor(cx - r - 6.0)))
        x2 = min(frame_bgr.shape[1], int(math.ceil(cx + r + 7.0)))
        y1 = max(0, int(math.floor(cy - r - 6.0)))
        y2 = min(frame_bgr.shape[0], int(math.ceil(cy + r + 7.0)))
        patch = frame_bgr[y1:y2, x1:x2]
        roi_patch = roi[y1:y2, x1:x2]

        if mode == "blob_assign":
            guide_patch = None
            if guide is not None:
                guide_patch = {k: (float(u) - float(x1), float(v) - float(y1)) for k, (u, v) in guide.items()}
            dots_patch = synth.detect_dot_centers_blob_assign(
                patch,
                self.dot_layout,
                roi_mask=roi_patch,
                guide_centres=guide_patch,
                guide_radius_px=guide_radius if guide_radius > 1.0 else None,
            )
            dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
        elif mode == "blob":
            dots_patch = synth.detect_dot_centers_blob(patch, roi_mask=roi_patch)
            dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
        else:
            dots_patch = synth.detect_dot_centers_bgr(
                patch,
                self.dot_layout,
                tol=int(tracking["dot_tol"]),
                roi_mask=roi_patch,
                guide_centres={k: (float(u) - float(x1), float(v) - float(y1)) for k, (u, v) in guide.items()} if guide is not None else None,
                guide_radius_px=guide_radius if guide_radius > 1.0 else None,
            )
            dots = {dot_id: (float(u) + float(x1), float(v) + float(y1)) for dot_id, (u, v) in dots_patch.items()}
        return dots

    def _dots_to_unit_sphere(self, circle: Tuple[float, float, float], dots: Dict[str, Tuple[float, float]]) -> np.ndarray:
        """Map image-space dot coordinates to approximate unit-sphere coordinates."""
        cx, cy, r_px = float(circle[0]), float(circle[1]), float(circle[2])
        if r_px <= 1e-9 or not dots:
            return np.zeros((0, 3), dtype=np.float64)
        uv = np.array(list(dots.values()), dtype=np.float64).reshape(-1, 2)
        x = (uv[:, 0] - cx) / r_px
        y = (uv[:, 1] - cy) / r_px
        if self.rot_deg == 90:
            x, y = -y, x
        elif self.rot_deg == 180:
            x, y = -x, -y
        elif self.rot_deg == 270:
            x, y = y, -x
        rr = x * x + y * y
        rr_clip = np.minimum(rr, 0.999)
        over = rr > rr_clip
        if np.any(over):
            s = np.sqrt(rr_clip[over] / np.maximum(1e-12, rr[over]))
            x[over] *= s
            y[over] *= s
            rr = rr_clip
        z = -np.sqrt(np.maximum(0.0, 1.0 - rr))
        return np.stack([x, y, z], axis=1).astype(np.float64)

    def _track_ortho(self, circle: Tuple[float, float, float], dots: Dict[str, Tuple[float, float]]) -> Tuple[np.ndarray, float]:
        """Legacy orthographic tracker retained for comparison, not the report path."""
        pts = self._dots_to_unit_sphere(circle, dots)
        if self.ortho_prev_pts is None or self.ortho_prev_pts.shape[0] < 3 or pts.shape[0] < 3:
            self.ortho_prev_pts = pts
            return self.ortho_r_abs.copy(), float("nan")

        A = self.ortho_prev_pts
        B = pts
        A_pred = (self.ortho_q_prev @ A.T).T
        cost = np.linalg.norm(A_pred[:, None, :] - B[None, :, :], axis=2)
        if B.shape[0] >= 4:
            Db = np.linalg.norm(B[:, None, :] - B[None, :, :], axis=2)
            np.fill_diagonal(Db, np.inf)
            dnn = float(np.median(np.min(Db, axis=1)))
        else:
            dnn = 1.0
        thr = float(np.clip(0.60 * dnn, 0.04, 0.80))

        if _linear_sum_assignment is not None:
            gated = cost.copy()
            gated[gated > thr] = 1e3
            r_ind, c_ind = _linear_sum_assignment(gated)
            aa = []
            bb = []
            for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
                if float(cost[ri, ci]) <= thr:
                    aa.append(A[ri])
                    bb.append(B[ci])
            A_m = np.array(aa, dtype=np.float64)
            B_m = np.array(bb, dtype=np.float64)
        else:
            pairs = []
            for ri in range(cost.shape[0]):
                for ci in range(cost.shape[1]):
                    c = float(cost[ri, ci])
                    if c <= thr:
                        pairs.append((c, ri, ci))
            pairs.sort(key=lambda item: item[0])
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
            resid = float("nan")
        else:
            Q = synth._kabsch_rotation(A_m, B_m)
            A_fit = (Q @ A_m.T).T
            resid = float(np.sqrt(np.mean(np.sum((A_fit - B_m) ** 2, axis=1))))
        self.ortho_q_prev = Q
        self.ortho_r_abs = Q @ self.ortho_r_abs
        self.ortho_prev_pts = pts
        return self.ortho_r_abs.copy(), resid

    def process_frame(self, frame_bgr: np.ndarray, truth: TruthFrame) -> TrackingObservation:
        """Run ball detection, dot detection, and pose recovery on one frame."""
        tracking = self.settings["tracking"]
        dot_mode = str(tracking["dot_detection_mode"]).strip().lower()
        circle_raw = synth.detect_ball_circle(frame_bgr)
        if circle_raw is None:
            return TrackingObservation(
                circle_success=False,
                pose_success=False,
                circle_raw=None,
                circle_used=None,
                dots={},
                R_est=self.last_R.copy(),
                t_est_cm=self.last_t.copy(),
                reproj_rms_px=float("nan"),
                rigid_resid_unit=float("nan"),
                status="circle_failed",
            )

        mode = str(tracking["pose_method"]).strip().lower()
        circle_used = self._circle_compensation_target(circle_raw, truth)
        t_circle_raw = synth.translation_from_circle(self.cam, float(self.settings["ball"]["radius_cm"]), circle_raw)
        if t_circle_raw is None:
            t_circle_raw = self.last_t.reshape(3, 1)
        t_circle = synth.translation_from_circle(self.cam, float(self.settings["ball"]["radius_cm"]), circle_used)
        if t_circle is None:
            t_circle = t_circle_raw
        if len(self.dot_layout) == 0:
            self.last_t = t_circle.reshape(3).copy()
            return TrackingObservation(
                circle_success=True,
                pose_success=False,
                circle_raw=tuple(circle_raw),
                circle_used=tuple(circle_used),
                dots={},
                R_est=self.last_R.copy(),
                t_est_cm=t_circle.reshape(3).copy(),
                reproj_rms_px=float("nan"),
                rigid_resid_unit=float("nan"),
                status="spin_unobservable_no_markers",
            )

        if mode == "pnp":
            dots = {}
            dots_use = {}
            solved = None
            if dot_mode == "geom_assign":
                candidates_raw = self._build_geom_assign_candidates(frame_bgr, circle_raw, t_circle_raw)
                best = None
                best_score = float("inf")
                best_raw = {}
                best_comp = {}
                R_pred = synth._predict_next_rotation(self.pose_history)
                use_geom_prediction = R_pred is not None and len(self.pose_history) >= 2
                for tag, dots_candidate_raw in candidates_raw:
                    dots_candidate = self._remap_dots_to_circle(circle_raw, dots_candidate_raw, circle_used)
                    dots_candidate_use = self._prune_dots_by_rim(circle_used, dots_candidate)
                    solved_candidate = None
                    if len(dots_candidate_use) >= 4:
                        solved_candidate = synth.solve_pnp_from_dots_pruned(
                            dots_candidate_use,
                            self.dot_layout,
                            self.K,
                            self.dist,
                            prev_rvec=self.prev_rvec,
                            prev_tvec=self.prev_tvec,
                            use_ransac=bool(tracking["pnp_use_ransac"] or self.prev_rvec is not None),
                            max_pred_err_px=float(tracking["pnp_max_pred_err_px"]) if float(tracking["pnp_max_pred_err_px"]) > 0.0 else None,
                            prune_reproj_px=2.8,
                            max_prune_iters=3,
                        )
                    if solved_candidate is None:
                        if not best_raw or len(dots_candidate_use) > len(best_comp):
                            best_raw = dict(dots_candidate_raw)
                            best_comp = dict(dots_candidate_use)
                        continue
                    cand_score = synth.candidate_pose_score(
                        float(solved_candidate[-1]),
                        np.asarray(solved_candidate[2], dtype=np.float64),
                        np.asarray(R_pred, dtype=np.float64) if use_geom_prediction else None,
                    )
                    if best is None or float(cand_score) < float(best_score):
                        best = solved_candidate
                        best_score = float(cand_score)
                        best_raw = dict(dots_candidate_raw)
                        best_comp = dict(dots_candidate_use)
                dots = dict(best_raw)
                dots_use = dict(best_comp)
                if best is not None:
                    rvec, tvec, R_cb, kept_dots, reproj_rms = best
                    dots_use = dict(kept_dots)
                    solved = (rvec, tvec, R_cb, float(reproj_rms))
            else:
                dots_raw = self._detect_dots(frame_bgr, circle_raw)
                dots = self._remap_dots_to_circle(circle_raw, dots_raw, circle_used)
                dots_use = self._prune_dots_by_rim(circle_used, dots)
                if len(dots_use) >= 4:
                    solved_basic = synth.solve_pnp_from_dots(
                        dots_use,
                        self.dot_layout,
                        self.K,
                        self.dist,
                        prev_rvec=self.prev_rvec,
                        prev_tvec=self.prev_tvec,
                        use_ransac=bool(tracking["pnp_use_ransac"]),
                        max_pred_err_px=float(tracking["pnp_max_pred_err_px"]) if float(tracking["pnp_max_pred_err_px"]) > 0.0 else None,
                    )
                    if solved_basic is not None:
                        rvec, tvec, R_cb = solved_basic
                        solved = (rvec, tvec, R_cb, _reprojection_rms(R_cb, tvec.reshape(3), dots_use, self.dot_layout, self.K))
            if solved is None:
                low_feature_status = "spin_unobservable_low_features" if len(dots_use) < 3 else "pose_failed"
                self.last_t = t_circle.reshape(3).copy()
                obs = TrackingObservation(
                    circle_success=True,
                    pose_success=False,
                    circle_raw=tuple(circle_raw),
                    circle_used=tuple(circle_used),
                    dots=dots_use,
                    R_est=self.last_R.copy(),
                    t_est_cm=t_circle.reshape(3).copy(),
                    reproj_rms_px=float("nan"),
                    rigid_resid_unit=float("nan"),
                        status=low_feature_status,
                )
            else:
                rvec, tvec, R_cb, reproj_rms = solved
                self.prev_rvec = rvec.copy()
                self.prev_tvec = tvec.copy()
                self.last_R = R_cb.copy()
                self.last_t = tvec.reshape(3).copy()
                obs = TrackingObservation(
                    circle_success=True,
                    pose_success=True,
                    circle_raw=tuple(circle_raw),
                    circle_used=tuple(circle_used),
                    dots=dots_use,
                    R_est=R_cb.copy(),
                    t_est_cm=tvec.reshape(3).copy(),
                    reproj_rms_px=float(reproj_rms),
                    rigid_resid_unit=float("nan"),
                    status="ok",
                )
                self._remember_pose(R_cb)
        elif mode == "spherelift":
            dots_raw = self._detect_dots(frame_bgr, circle_raw)
            dots = self._remap_dots_to_circle(circle_raw, dots_raw, circle_used)
            pose = synth.estimate_pose_sphere_lift(
                self.cam,
                circle_used,
                dots,
                self.dot_layout,
                ball_radius_cm=float(self.settings["ball"]["radius_cm"]),
                min_view_cos=float(tracking["spherelift_min_view_cos"]),
            )
            if pose is None:
                obs = TrackingObservation(
                    circle_success=True,
                    pose_success=False,
                    circle_raw=tuple(circle_raw),
                    circle_used=tuple(circle_used),
                    dots=dots,
                    R_est=self.last_R.copy(),
                    t_est_cm=self.last_t.copy(),
                    reproj_rms_px=float("nan"),
                    rigid_resid_unit=float("nan"),
                    status="pose_failed",
                )
            else:
                R_cb, t_cm = pose
                self.last_R = R_cb.copy()
                self.last_t = t_cm.reshape(3).copy()
                obs = TrackingObservation(
                    circle_success=True,
                    pose_success=True,
                    circle_raw=tuple(circle_raw),
                    circle_used=tuple(circle_used),
                    dots=dots,
                    R_est=R_cb.copy(),
                    t_est_cm=t_cm.reshape(3).copy(),
                    reproj_rms_px=_reprojection_rms(R_cb, t_cm.reshape(3), dots, self.dot_layout, self.K),
                    rigid_resid_unit=float("nan"),
                    status="ok",
                )
                self._remember_pose(R_cb)
        else:
            dots_raw = self._detect_dots(frame_bgr, circle_raw)
            dots = self._remap_dots_to_circle(circle_raw, dots_raw, circle_used)
            R_cb, resid = self._track_ortho(circle_used, dots)
            t_cm = t_circle
            if t_cm is None:
                t_cm = self.last_t.reshape(3, 1)
                pose_success = False
            else:
                pose_success = len(dots) >= 3
                self.last_t = t_cm.reshape(3).copy()
            self.last_R = R_cb.copy()
            obs = TrackingObservation(
                circle_success=True,
                pose_success=pose_success,
                circle_raw=tuple(circle_raw),
                circle_used=tuple(circle_used),
                dots=dots,
                R_est=R_cb.copy(),
                t_est_cm=t_cm.reshape(3).copy(),
                reproj_rms_px=float("nan"),
                rigid_resid_unit=float(resid),
                status="ok" if pose_success else ("spin_unobservable_low_features" if len(dots) < 3 else "translation_failed"),
            )
            if pose_success:
                self._remember_pose(R_cb)

        self.prev_circle_raw = tuple(circle_raw)
        if obs.dots:
            self.prev_dots = dict(obs.dots)
        return obs


def _render_overlay(
    frame_bgr: np.ndarray,
    truth: TruthFrame,
    obs: TrackingObservation,
    spin_series: Dict[str, Any],
    settings: Dict[str, Any],
    proc_fps: float,
) -> np.ndarray:
    img = frame_bgr.copy()
    center_true = (float(truth.center_px[0]), float(truth.center_px[1]))
    radius_true = float(truth.radius_px)
    if obs.circle_raw is not None:
        cx, cy, r = obs.circle_raw
        cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(r)), (255, 0, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(round(cx)), int(round(cy))), 3, (0, 255, 0), -1, lineType=cv2.LINE_AA)

    for dot_id, (u, v) in obs.dots.items():
        cv2.circle(img, (int(round(u)), int(round(v))), 5, (0, 0, 0), 2, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(round(u)), int(round(v))), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        if bool(settings["tracking"].get("show_dot_labels", False)):
            cv2.putText(img, str(dot_id), (int(round(u)) + 6, int(round(v)) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    _draw_cross(img, int(round(center_true[0])), int(round(center_true[1])), 7, (0, 0, 255), 2)
    _draw_axis_indicator(img, center_true, radius_true, truth.axis_cam, (0, 255, 255), "axis_true")

    estimator_name = str(spin_series.get("meta", {}).get("filter_kind", "causal_vec_kalman"))
    est_axis = np.asarray(spin_series["axis_est"][-1], dtype=np.float64) if len(spin_series["axis_est"]) else None
    est_rpm = float(spin_series["rpm_est"][-1]) if len(spin_series["rpm_est"]) else float("nan")
    if est_axis is not None and obs.circle_used is not None and np.all(np.isfinite(est_axis)) and float(np.linalg.norm(est_axis)) > 1e-9:
        center_est = (float(obs.circle_used[0]), float(obs.circle_used[1]))
        radius_est = float(obs.circle_used[2])
        _draw_axis_indicator(img, center_est, radius_est, est_axis, (255, 255, 0), "axis_est")

    _draw_frame_axes_legend(img, anchor_xy=(img.shape[1] - 275, 130))

    lines = [
        f"mode={settings['mode']}  fps={float(settings['fps']):.1f}  proc_fps={proc_fps:.1f}",
        f"RPM true={truth.rpm:.2f}  est({estimator_name})={est_rpm:.2f}" if math.isfinite(est_rpm) else f"RPM true={truth.rpm:.2f}  est({estimator_name})=nan",
        f"axis_true_cam={_fmt_vec(truth.axis_cam)}",
    ]
    if est_axis is not None and np.all(np.isfinite(est_axis)) and float(np.linalg.norm(est_axis)) > 1e-9:
        ang = synth._angle_between_unit(est_axis, truth.axis_cam) * 180.0 / math.pi
        lines.append(f"axis_est_cam={_fmt_vec(est_axis)}  axis_err_deg={ang:.3f}")
    else:
        lines.append("axis_est_cam=[waiting]  axis_err_deg=nan")
    lines.append(
        f"circle={int(obs.circle_success)}  pose={int(obs.pose_success)}  dots={len(obs.dots)}  reproj_px={obs.reproj_rms_px:.3f}"
        if math.isfinite(obs.reproj_rms_px)
        else f"circle={int(obs.circle_success)}  pose={int(obs.pose_success)}  dots={len(obs.dots)}  rigid_resid={obs.rigid_resid_unit:.4f}"
    )
    lines.append(f"status={obs.status}")
    if len(spin_series["rpm_est"]) > 0:
        lines.append(f"RPM est={float(spin_series['rpm_est'][-1]):.2f}")
    if len(spin_series["rpm_meas"]) > 0:
        lines.append(f"RPM meas={float(spin_series['rpm_meas'][-1]):.2f}")
    if len(obs.dots) < 3:
        lines.append("warning=trajectory observable; spin/orientation under-constrained")
    _draw_text_box(img, lines, origin_xy=(20, 28), font_scale=0.56)

    return img


def normalize_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise app settings using the shared preset validator."""
    return settings_helpers.normalize_settings(
        settings,
        builtin_presets=BUILTIN_PRESETS,
        default_output_root=DEFAULT_OUTPUT_ROOT,
        default_preset_name=DEFAULT_PRESET_NAME,
    )


class SessionRunner:
    """Run a full render-track-estimate session.

    A session produces ground-truth synthetic frames, processes each frame with
    ``LiveTracker``, updates live plots, optionally writes output artefacts, and
    returns a summary payload for the GUI.
    """

    def __init__(
        self,
        settings: Dict[str, Any],
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[Event] = None,
        pause_event: Optional[Event] = None,
        realtime: bool = True,
    ):
        self.settings = normalize_settings(settings)
        self.callback = callback
        self.stop_event = stop_event or Event()
        self.pause_event = pause_event or Event()
        self.realtime = bool(realtime)
        self.cam = synth.CameraSpec(
            width_px=int(self.settings["camera"]["width_px"]),
            height_px=int(self.settings["camera"]["height_px"]),
            focal_px=float(self.settings["camera"]["focal_px"]),
            principal_cx=float(self.settings["camera"]["width_px"]) / 2.0,
            principal_cy=float(self.settings["camera"]["height_px"]) / 2.0,
        )
        self.K = synth.camera_matrix(self.cam)
        self.ball_nominal = _nominal_ball(self.settings, self.cam)
        self.dot_layout = _build_app_dot_layout(
            radius_cm=float(self.settings["ball"]["radius_cm"]),
            num_dots=int(self.settings["ball"]["num_dots"]),
        )
        self.tracker = LiveTracker(self.settings, self.cam, self.dot_layout, self.K)
        self.sim = _build_simulator(self.settings, self.cam, self.K)

        self.times: List[float] = []
        self.truth_rotations: List[np.ndarray] = []
        self.truth_rpm: List[float] = []
        self.truth_axis: List[np.ndarray] = []
        self.truth_t_cm: List[np.ndarray] = []
        self.truth_center_px: List[np.ndarray] = []
        self.truth_radius_px: List[float] = []
        self.truth_pos_m: List[np.ndarray] = []
        self.truth_vel_m_s: List[np.ndarray] = []

        self.obs_circle_success: List[bool] = []
        self.obs_pose_success: List[bool] = []
        self.obs_dot_count: List[int] = []
        self.obs_reproj_px: List[float] = []
        self.obs_rigid_resid: List[float] = []
        self.obs_rotations: List[np.ndarray] = []
        self.obs_t_cm: List[np.ndarray] = []
        self.obs_center_px: List[np.ndarray] = []
        self.obs_status: List[str] = []
        self.proc_times_s: List[float] = []

        self.session_dir: Optional[Path] = None
        self.frames_dir: Optional[Path] = None
        self.preview_writer: Optional[cv2.VideoWriter] = None
        self.live_overlay_writer: Optional[cv2.VideoWriter] = None
        self.last_plot_snapshot: Optional[Dict[str, Any]] = None

    def _emit(self, payload: Dict[str, Any]) -> None:
        """Send a status/frame/done/error payload to the UI callback."""
        if self.callback is not None:
            self.callback(payload)

    def _session_dir(self) -> Path:
        """Build a timestamped output directory for a recorded session."""
        root = Path(self.settings["record"]["output_root"]).resolve()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{self.settings['session_name']}_{stamp}"
        return root / name

    def _prepare_recording(self) -> None:
        """Create output folders and video writers when recording is enabled."""
        if not bool(self.settings["record"]["enabled"]):
            return
        self.session_dir = self._session_dir()
        if self.session_dir.exists():
            render_helpers.safe_rmtree(self.session_dir)
        self.frames_dir = self.session_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        if bool(self.settings["record"]["save_preview_video"]):
            self.preview_writer = _open_video_writer(self.session_dir / "preview.mp4", float(self.settings["fps"]), (int(self.cam.width_px), int(self.cam.height_px)))
        if bool(self.settings["record"]["save_live_overlay_video"]):
            self.live_overlay_writer = _open_video_writer(self.session_dir / "live_overlay.mp4", float(self.settings["fps"]), (int(self.cam.width_px), int(self.cam.height_px)))

    def _close_recorders(self) -> None:
        """Release any OpenCV video writers held by the session."""
        for writer in (self.preview_writer, self.live_overlay_writer):
            if writer is not None:
                writer.release()
        self.preview_writer = None
        self.live_overlay_writer = None

    def _render_truth_frame(self, truth: TruthFrame) -> np.ndarray:
        """Render one synthetic frame from the ground-truth pose and motion state."""
        base_img, sphere_mask = _render_dynamic_ball_base(
            self.cam,
            center_px=(float(truth.center_px[0]), float(truth.center_px[1])),
            radius_px=float(truth.radius_px),
            base_bgr=tuple(int(v) for v in self.settings["ball"]["base_bgr"]),
            supersample=int(self.settings["ball"]["supersample"]),
        )
        return synth.render_frame(
            base_img,
            sphere_mask=sphere_mask,
            dot_specs=self.dot_layout,
            R_cb=truth.R_cb,
            t_cm=truth.t_cm.reshape(3, 1),
            cam=self.cam,
            K=self.K,
            dot_radius_cm=float(self.settings["ball"]["dot_radius_cm"]),
        )

    def _current_plot_snapshot(self, spin_series: Dict[str, Any]) -> Dict[str, Any]:
        """Assemble arrays needed by live plots and saved trajectory figures."""
        truth_pos = np.array(self.truth_pos_m, dtype=np.float64) if self.truth_pos_m else np.zeros((0, 3), dtype=np.float64)
        est_pos = np.array(self.obs_t_cm, dtype=np.float64) / 100.0 if self.obs_t_cm else np.zeros((0, 3), dtype=np.float64)
        truth_center = np.array(self.truth_center_px, dtype=np.float64) if self.truth_center_px else np.zeros((0, 2), dtype=np.float64)
        est_center = np.array(self.obs_center_px, dtype=np.float64) if self.obs_center_px else np.zeros((0, 2), dtype=np.float64)
        fit_window = max(5, int(round(float(self.settings["estimators"]["velocity_window_s"]) * float(self.settings["fps"]))))
        t_speed_true, speed_true = _speed_from_positions(truth_pos, 1.0 / float(self.settings["fps"]), fit_window)
        reproj = np.asarray(self.obs_reproj_px, dtype=np.float64) if self.obs_reproj_px else None
        dot_counts = np.asarray(self.obs_dot_count, dtype=np.float64) if self.obs_dot_count else None
        t_speed_est, speed_est = _speed_from_positions(
            est_pos,
            1.0 / float(self.settings["fps"]),
            fit_window,
            reproj_rms_px=reproj,
            dot_counts=dot_counts,
        )
        snap = {
            "time_truth": np.array(self.times, dtype=np.float64),
            "rpm_true": np.array(self.truth_rpm, dtype=np.float64),
            "spin_series": spin_series,
            "traj2d_true": truth_center,
            "traj2d_est": est_center,
            "traj3d_true": truth_pos,
            "traj3d_est": est_pos,
            "t_speed_true": t_speed_true,
            "speed_true": speed_true,
            "t_speed_est": t_speed_est,
            "speed_est": speed_est,
        }
        self.last_plot_snapshot = snap
        return snap

    def _record_frame(self, frame_bgr: np.ndarray, overlay_bgr: np.ndarray, truth: TruthFrame) -> None:
        """Write raw frames and video frames for a recorded session."""
        if self.frames_dir is not None:
            frame_name = f"frame_{truth.frame_index:06d}.png"
            cv2.imwrite(str(self.frames_dir / frame_name), frame_bgr)
        if self.preview_writer is not None:
            self.preview_writer.write(frame_bgr)
        if self.live_overlay_writer is not None:
            self.live_overlay_writer.write(overlay_bgr)

    def _write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        """Write an indented JSON artefact, creating parent folders if needed."""
        _ensure_parent(path)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_timeseries_csv(self, path: Path, spin_series: Dict[str, Any]) -> None:
        """Write frame-by-frame truth, estimate, and tracking-quality values."""
        _ensure_parent(path)
        rpm_est = np.asarray(spin_series["rpm_est"], dtype=np.float64)
        axis_est = np.asarray(spin_series["axis_est"], dtype=np.float64)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_idx",
                    "time_s",
                    "rpm_true",
                    "rpm_est",
                    "axis_est_x",
                    "axis_est_y",
                    "axis_est_z",
                    "axis_true_x",
                    "axis_true_y",
                    "axis_true_z",
                    "center_true_u",
                    "center_true_v",
                    "center_est_u",
                    "center_est_v",
                    "t_true_x_cm",
                    "t_true_y_cm",
                    "t_true_z_cm",
                    "t_est_x_cm",
                    "t_est_y_cm",
                    "t_est_z_cm",
                    "circle_success",
                    "pose_success",
                    "dot_count",
                    "reproj_rms_px",
                    "rigid_resid_unit",
                    "status",
                ]
            )
            for i, t_s in enumerate(self.times):
                axis = np.asarray(self.truth_axis[i], dtype=np.float64).reshape(3)
                center_true = np.asarray(self.truth_center_px[i], dtype=np.float64).reshape(2)
                center_est = np.asarray(self.obs_center_px[i], dtype=np.float64).reshape(2)
                t_true = np.asarray(self.truth_t_cm[i], dtype=np.float64).reshape(3)
                t_est = np.asarray(self.obs_t_cm[i], dtype=np.float64).reshape(3)
                axis_est_i = axis_est[i].reshape(3) if axis_est.shape[0] > i else np.full((3,), np.nan, dtype=np.float64)
                rpm_est_i = float(rpm_est[i]) if rpm_est.shape[0] > i else float("nan")
                writer.writerow(
                    [
                        i,
                        float(t_s),
                        float(self.truth_rpm[i]),
                        rpm_est_i,
                        float(axis_est_i[0]),
                        float(axis_est_i[1]),
                        float(axis_est_i[2]),
                        float(axis[0]),
                        float(axis[1]),
                        float(axis[2]),
                        float(center_true[0]),
                        float(center_true[1]),
                        float(center_est[0]),
                        float(center_est[1]),
                        float(t_true[0]),
                        float(t_true[1]),
                        float(t_true[2]),
                        float(t_est[0]),
                        float(t_est[1]),
                        float(t_est[2]),
                        int(self.obs_circle_success[i]),
                        int(self.obs_pose_success[i]),
                        int(self.obs_dot_count[i]),
                        float(self.obs_reproj_px[i]),
                        float(self.obs_rigid_resid[i]),
                        str(self.obs_status[i]),
                    ]
                )

    def _write_summary_csv(self, path: Path, summary: Dict[str, Any]) -> None:
        """Write a one-row flattened summary CSV for quick spreadsheet review."""
        flat = _flatten_dict(summary)
        _ensure_parent(path)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(flat.keys()))
            writer.writerow(list(flat.values()))

    def _save_trajectory_plots(self, out_dir: Path, snapshot: Dict[str, Any]) -> None:
        """Save quick-look RPM, 2D trajectory, 3D trajectory, and speed plots."""
        traj2d_true = np.asarray(snapshot["traj2d_true"], dtype=np.float64)
        traj2d_est = np.asarray(snapshot["traj2d_est"], dtype=np.float64)
        traj3d_true = np.asarray(snapshot["traj3d_true"], dtype=np.float64)
        traj3d_est = np.asarray(snapshot["traj3d_est"], dtype=np.float64)
        t_truth = np.asarray(snapshot["time_truth"], dtype=np.float64)
        rpm_true = np.asarray(snapshot["rpm_true"], dtype=np.float64)
        spin = snapshot["spin_series"]

        plt.figure(figsize=(7, 6))
        if traj2d_true.size:
            plt.plot(traj2d_true[:, 0], traj2d_true[:, 1], "k--", linewidth=2.0, label="true")
            plt.scatter(traj2d_true[0, 0], traj2d_true[0, 1], c="k", s=28, marker="o")
            plt.scatter(traj2d_true[-1, 0], traj2d_true[-1, 1], c="k", s=40, marker="x")
        if traj2d_est.size:
            plt.plot(traj2d_est[:, 0], traj2d_est[:, 1], color="tab:cyan", linewidth=2.2, label="estimated")
            plt.scatter(traj2d_est[0, 0], traj2d_est[0, 1], c="tab:cyan", s=24, marker="o")
            plt.scatter(traj2d_est[-1, 0], traj2d_est[-1, 1], c="tab:cyan", s=36, marker="x")
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal", adjustable="box")
        if traj2d_true.size or traj2d_est.size:
            all_u = np.concatenate([arr[:, 0] for arr in [traj2d_true, traj2d_est] if arr.size])
            all_v = np.concatenate([arr[:, 1] for arr in [traj2d_true, traj2d_est] if arr.size])
            plt.xlim(*_limits_with_pad(all_u, frac=0.04, min_pad=6.0))
            v_lo, v_hi = _limits_with_pad(all_v, frac=0.04, min_pad=6.0)
            plt.ylim(v_hi, v_lo)
        plt.xlabel("u (px)")
        plt.ylabel("v (px)")
        plt.title("2D Image-Space Trajectory")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()
        plt.savefig(str(out_dir / "trajectory_2d.png"), dpi=200)
        plt.close()

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        if traj3d_true.size:
            ax.plot(traj3d_true[:, 0], traj3d_true[:, 1], traj3d_true[:, 2], "k--", linewidth=2.0, label="true")
            ax.scatter(traj3d_true[0, 0], traj3d_true[0, 1], traj3d_true[0, 2], c="k", s=24, marker="o")
            ax.scatter(traj3d_true[-1, 0], traj3d_true[-1, 1], traj3d_true[-1, 2], c="k", s=36, marker="x")
        if traj3d_est.size:
            ax.plot(traj3d_est[:, 0], traj3d_est[:, 1], traj3d_est[:, 2], color="tab:cyan", linewidth=2.2, label="estimated")
            ax.scatter(traj3d_est[0, 0], traj3d_est[0, 1], traj3d_est[0, 2], c="tab:cyan", s=24, marker="o")
            ax.scatter(traj3d_est[-1, 0], traj3d_est[-1, 1], traj3d_est[-1, 2], c="tab:cyan", s=36, marker="x")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("3D Trajectory")
        if traj3d_true.size or traj3d_est.size:
            all_xyz = np.concatenate([arr for arr in [traj3d_true, traj3d_est] if arr.size], axis=0)
            _set_equal_3d_axes(ax, all_xyz)
        ax.view_init(elev=24, azim=-58)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(str(out_dir / "trajectory_3d.png"), dpi=200)
        plt.close(fig)

        plt.figure(figsize=(8, 4))
        if t_truth.size:
            plt.plot(t_truth, rpm_true, "k--", linewidth=2.0, label="true")
        if len(spin["rpm_est"]):
            label = str(spin.get("meta", {}).get("filter_kind", "causal_vec_kalman"))
            plt.plot(spin["t_est"], spin["rpm_est"], color="tab:cyan", linewidth=2.2, label=label)
        plt.xlabel("Time (s)")
        plt.ylabel("RPM")
        plt.title("RPM Estimate")
        plt.grid(True, alpha=0.3)
        if t_truth.size or len(spin["rpm_est"]):
            xmax_candidates: List[float] = []
            if t_truth.size:
                xmax_candidates.append(float(t_truth[-1]))
            if len(spin["t_est"]):
                xmax_candidates.append(float(spin["t_est"][-1]))
            xmax = max(xmax_candidates)
            plt.xlim(0.0, xmax)
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()
        plt.savefig(str(out_dir / "rpm_compare.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(8, 4))
        if len(snapshot["t_speed_true"]):
            plt.plot(snapshot["t_speed_true"], snapshot["speed_true"], "k--", linewidth=2.0, label="true")
        if len(snapshot["t_speed_est"]):
            plt.plot(snapshot["t_speed_est"], snapshot["speed_est"], color="tab:cyan", linewidth=2.2, label="estimated")
        plt.xlabel("Time (s)")
        plt.ylabel("Speed (m/s)")
        plt.title("3D Speed vs Time")
        plt.grid(True, alpha=0.3)
        if len(snapshot["speed_true"]) or len(snapshot["speed_est"]):
            ymax = 0.0
            if len(snapshot["speed_true"]):
                ymax = max(ymax, float(np.nanmax(snapshot["speed_true"])))
            if len(snapshot["speed_est"]):
                ymax = max(ymax, float(np.nanmax(snapshot["speed_est"])))
            plt.ylim(max(0.0, -0.05 * ymax), ymax * 1.08 + 1e-6)
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()
        plt.savefig(str(out_dir / "speed_3d.png"), dpi=200)
        plt.close()

    def _build_summary(self, spin_series: Dict[str, Any]) -> Dict[str, Any]:
        """Compute aggregate tracking, spin, pose, trajectory, and speed metrics."""
        circle_pct = 100.0 * float(np.mean(np.asarray(self.obs_circle_success, dtype=np.float64))) if self.obs_circle_success else float("nan")
        pose_pct = 100.0 * float(np.mean(np.asarray(self.obs_pose_success, dtype=np.float64))) if self.obs_pose_success else float("nan")
        dots = np.asarray(self.obs_dot_count, dtype=np.float64)
        reproj = np.asarray([x for x in self.obs_reproj_px if math.isfinite(x)], dtype=np.float64)
        rigid = np.asarray([x for x in self.obs_rigid_resid if math.isfinite(x)], dtype=np.float64)
        proc = np.asarray(self.proc_times_s, dtype=np.float64)
        estimator_name = str(spin_series.get("meta", {}).get("filter_kind", "causal_vec_kalman"))
        est_rpm = float(spin_series["rpm_est"][-1]) if len(spin_series["rpm_est"]) else float("nan")
        est_axis = np.asarray(spin_series["axis_est"][-1], dtype=np.float64) if len(spin_series["axis_est"]) else None
        axis_err_deg = float("nan")
        if est_axis is not None and self.truth_axis and np.all(np.isfinite(est_axis)) and float(np.linalg.norm(est_axis)) > 1e-9:
            axis_err_deg = synth._angle_between_unit(est_axis, self.truth_axis[-1]) * 180.0 / math.pi
        rpm_true_mean = float(np.mean(np.asarray(self.truth_rpm, dtype=np.float64))) if self.truth_rpm else float("nan")
        summary = {
            "mode": self.settings["mode"],
            "session_name": self.settings["session_name"],
            "frames": int(len(self.times)),
            "circle_detect_pct": float(circle_pct),
            "pose_success_pct": float(pose_pct),
            "dot_count_median": float(np.median(dots)) if dots.size else float("nan"),
            "dot_count_p95": float(np.percentile(dots, 95)) if dots.size else float("nan"),
            "reproj_rms_mean_px": float(np.mean(reproj)) if reproj.size else float("nan"),
            "reproj_rms_p95_px": float(np.percentile(reproj, 95)) if reproj.size else float("nan"),
            "rigid_resid_mean": float(np.mean(rigid)) if rigid.size else float("nan"),
            "processing_fps_mean": float(np.mean(1.0 / np.maximum(proc, 1e-12))) if proc.size else float("nan"),
            "rpm_true_mean": rpm_true_mean,
            "rpm_est_latest": float(est_rpm),
            "spin_estimator": estimator_name,
            "axis_error_latest_deg": float(axis_err_deg),
            "rpm_est_mean": float(np.mean(spin_series["rpm_est"])) if len(spin_series["rpm_est"]) else float("nan"),
            "kf_q_mean": float(spin_series.get("kf_info", {}).get("Q", float("nan"))),
            "kf_r_mean": float(spin_series.get("kf_info", {}).get("R", float("nan"))),
            "kf_gated_pct": float(spin_series.get("kf_info", {}).get("gated_pct", float("nan"))),
            "settings": self.settings,
        }
        return summary

    def _finalize_recording(self, spin_series: Dict[str, Any]) -> Dict[str, Any]:
        """Write final artefacts and return the session summary."""
        if self.session_dir is None:
            return self._build_summary(spin_series)
        params_path = self.session_dir / "params.json"
        app_settings_path = self.session_dir / "app_settings.json"
        gt_path = self.session_dir / "gt_pose.json"
        app_summary_path = self.session_dir / "app_summary.json"
        compat_params = {
            "camera_tvec_cm": [float(v) for v in np.asarray(self.truth_t_cm[0], dtype=np.float64).reshape(3)],
            "ball_center_px": [float(v) for v in np.asarray(self.truth_center_px[0], dtype=np.float64).reshape(2)],
            "ball_radius_px": int(self.settings["ball"]["radius_px"]),
            "ball_radius_cm": float(self.settings["ball"]["radius_cm"]),
            "spin_rpm": float(np.mean(np.asarray(self.truth_rpm, dtype=np.float64))) if self.truth_rpm else float(self.settings["spin"]["rpm"]),
        }
        self._write_json(params_path, compat_params)
        self._write_json(app_settings_path, self.settings)
        gt_payload = {
            "time_s": [float(v) for v in self.times],
            "rpm_true": [float(v) for v in self.truth_rpm],
            "axis_true_cam": [[float(c) for c in np.asarray(v, dtype=np.float64).reshape(3)] for v in self.truth_axis],
            "tvec_true_cm": [[float(c) for c in np.asarray(v, dtype=np.float64).reshape(3)] for v in self.truth_t_cm],
            "ball_center_true_px": [[float(c) for c in np.asarray(v, dtype=np.float64).reshape(2)] for v in self.truth_center_px],
            "ball_radius_true_px": [float(v) for v in self.truth_radius_px],
        }
        self._write_json(gt_path, gt_payload)
        shared_summary: Optional[Dict[str, Any]] = None
        try:
            shared_summary = synth.run_tracking_and_plots(
                test_dir=self.session_dir,
                dot_layout=self.dot_layout,
                cam=self.cam,
                ball=self.ball_nominal,
                fps=float(self.settings["fps"]),
                rpm_true=float(np.mean(np.asarray(self.truth_rpm, dtype=np.float64))) if self.truth_rpm else float(self.settings["spin"]["rpm"]),
                axis_true=np.asarray(self.truth_axis[-1], dtype=np.float64) if self.truth_axis else _parse_vec3(self.settings["spin"]["axis_cam"], unit=True),
                pose_method=str(self.settings["tracking"]["pose_method"]),
                omega_inst_window_s=0.0,
                omega_smooth_window_s=float(self.settings["estimators"]["velocity_window_s"]),
                dot_detection_mode=str(self.settings["tracking"]["dot_detection_mode"]),
                dot_tol=int(self.settings["tracking"]["dot_tol"]),
                dot_track_radius_px=float(self.settings["tracking"]["dot_track_radius_px"]),
                circle_compensate_mode=str(self.settings["tracking"]["circle_compensate_mode"]),
                pnp_max_rim_ratio=float(self.settings["tracking"]["pnp_max_rim_ratio"]),
                pnp_use_ransac=bool(self.settings["tracking"]["pnp_use_ransac"]),
                pnp_max_pred_err_px=float(self.settings["tracking"]["pnp_max_pred_err_px"]),
                spherelift_min_view_cos=float(self.settings["tracking"]["spherelift_min_view_cos"]),
                ortho_track_xy_rot_deg=int(self.settings["tracking"]["ortho_track_xy_rot_deg"]),
                overlay_fps=float(self.settings["fps"]),
                overlay_axis_mode=str(self.settings["tracking"]["overlay_axis_mode"]),
                overlay_estimator="causal",
                truth_rotations_cb=self.truth_rotations,
                rpm_true_per_frame=np.asarray(self.truth_rpm, dtype=np.float64),
                axis_true_per_frame=np.asarray(self.truth_axis, dtype=np.float64),
                tvec_true_per_frame=np.asarray(self.truth_t_cm, dtype=np.float64),
                ball_center_true_px_per_frame=np.asarray(self.truth_center_px, dtype=np.float64),
            )
        except Exception as exc:
            (self.session_dir / "tracking_export_error.txt").write_text(str(exc), encoding="utf-8")
        snapshot = self.last_plot_snapshot if self.last_plot_snapshot is not None else self._current_plot_snapshot(spin_series)
        self._save_trajectory_plots(self.session_dir, snapshot)
        if shared_summary is None:
            self._write_timeseries_csv(self.session_dir / "timeseries.csv", spin_series)
            shared_summary = self._build_summary(spin_series)
            self._write_summary_csv(self.session_dir / "summary.csv", shared_summary)
            self._write_json(self.session_dir / "summary.json", shared_summary)
        self._write_json(app_summary_path, shared_summary)
        return shared_summary

    def run(self) -> Dict[str, Any]:
        """Execute the configured session until duration, stop, or error."""
        try:
            self._prepare_recording()
            dt = 1.0 / float(self.settings["fps"])
            total_frames = None if bool(self.settings["continuous"]) else max(1, int(round(float(self.settings["duration_s"]) * float(self.settings["fps"]))))
            plot_step = max(1, int(round(float(self.settings["fps"]) / max(1.0, float(self.settings["display"]["plot_refresh_hz"])))))
            frame_idx = 0
            while not self.stop_event.is_set():
                if total_frames is not None and frame_idx >= int(total_frames):
                    break
                if self.pause_event.is_set():
                    time.sleep(0.02)
                    continue

                t_start = time.perf_counter()
                truth = self.sim.next_frame()
                frame_bgr = self._render_truth_frame(truth)
                obs = self.tracker.process_frame(frame_bgr, truth)

                self.times.append(float(truth.time_s))
                self.truth_rotations.append(truth.R_cb.copy())
                self.truth_rpm.append(float(truth.rpm))
                self.truth_axis.append(truth.axis_cam.copy())
                self.truth_t_cm.append(truth.t_cm.copy())
                self.truth_center_px.append(truth.center_px.copy())
                self.truth_radius_px.append(float(truth.radius_px))
                self.truth_pos_m.append(truth.position_m.copy())
                self.truth_vel_m_s.append(truth.velocity_m_s.copy())

                self.obs_circle_success.append(bool(obs.circle_success))
                self.obs_pose_success.append(bool(obs.pose_success))
                self.obs_dot_count.append(int(len(obs.dots)))
                self.obs_reproj_px.append(float(obs.reproj_rms_px))
                self.obs_rigid_resid.append(float(obs.rigid_resid_unit))
                self.obs_rotations.append(obs.R_est.copy())
                self.obs_t_cm.append(obs.t_est_cm.copy())
                if obs.circle_used is not None:
                    self.obs_center_px.append(np.array([float(obs.circle_used[0]), float(obs.circle_used[1])], dtype=np.float64))
                elif obs.circle_raw is not None:
                    self.obs_center_px.append(np.array([float(obs.circle_raw[0]), float(obs.circle_raw[1])], dtype=np.float64))
                else:
                    self.obs_center_px.append(np.array([float("nan"), float("nan")], dtype=np.float64))
                self.obs_status.append(str(obs.status))

                spin_series = _compute_spin_series(self.obs_rotations, float(self.settings["fps"]), self.settings)
                proc_s = float(time.perf_counter() - t_start)
                self.proc_times_s.append(proc_s)
                proc_fps = 1.0 / max(1e-12, proc_s)
                overlay_bgr = _render_overlay(frame_bgr, truth, obs, spin_series, self.settings, proc_fps)

                if self.session_dir is not None:
                    self._record_frame(frame_bgr, overlay_bgr, truth)

                payload = {
                    "kind": "frame",
                    "frame_bgr": overlay_bgr,
                    "metrics": {
                        "frame_index": int(frame_idx),
                        "time_s": float(truth.time_s),
                        "proc_fps": float(proc_fps),
                        "truth_rpm": float(truth.rpm),
                        "dot_count": int(len(obs.dots)),
                        "circle_success": bool(obs.circle_success),
                        "pose_success": bool(obs.pose_success),
                        "reproj_rms_px": float(obs.reproj_rms_px),
                        "status": str(obs.status),
                        "truth_axis_cam": truth.axis_cam.copy(),
                        "truth_velocity_m_s": truth.velocity_m_s.copy(),
                        "truth_position_m": truth.position_m.copy(),
                        "estimator_name": str(spin_series.get("meta", {}).get("filter_kind", "causal_vec_kalman")),
                        "rpm_estimate": float(spin_series["rpm_est"][-1]) if len(spin_series["rpm_est"]) else float("nan"),
                        "axis_est_cam": np.asarray(spin_series["axis_est"][-1], dtype=np.float64).copy() if len(spin_series["axis_est"]) else np.array([float("nan")] * 3, dtype=np.float64),
                    },
                }
                if frame_idx % plot_step == 0:
                    payload["plots"] = self._current_plot_snapshot(spin_series)
                self._emit(payload)

                if self.realtime:
                    sleep_s = max(0.0, dt - (time.perf_counter() - t_start))
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                frame_idx += 1

            spin_series = _compute_spin_series(self.obs_rotations, float(self.settings["fps"]), self.settings)
            self._current_plot_snapshot(spin_series)
            self._close_recorders()
            summary = self._finalize_recording(spin_series)
            payload = {
                "kind": "done",
                "summary": summary,
                "plots": self.last_plot_snapshot,
                "session_dir": str(self.session_dir) if self.session_dir is not None else "",
            }
            self._emit(payload)
            return payload
        except Exception as exc:
            self._close_recorders()
            err = {
                "kind": "error",
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            self._emit(err)
            raise


def migrate_recorded_session(session_dir: Path | str) -> Dict[str, Any]:
    """Reprocess an old recorded session and write updated summary artefacts."""
    session_dir = Path(session_dir).resolve()
    app_settings_path = session_dir / "app_settings.json"
    gt_pose_path = session_dir / "gt_pose.json"
    frames_dir = session_dir / "frames"
    if not app_settings_path.exists():
        raise FileNotFoundError(f"Missing app_settings.json in {session_dir}")
    if not gt_pose_path.exists():
        raise FileNotFoundError(f"Missing gt_pose.json in {session_dir}")
    if not frames_dir.exists():
        raise FileNotFoundError(f"Missing frames directory in {session_dir}")

    settings = normalize_settings(_load_json_dict(app_settings_path))
    gt = _load_json_dict(gt_pose_path)

    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("frame_*.jpeg"))
    if not frame_paths:
        raise RuntimeError(f"No frame images found in {frames_dir}")

    times = np.asarray(gt.get("time_s", []), dtype=np.float64)
    rpm_true = np.asarray(gt.get("rpm_true", []), dtype=np.float64)
    axis_true = np.asarray(gt.get("axis_true_cam", []), dtype=np.float64)
    tvec_true_cm = np.asarray(gt.get("tvec_true_cm", []), dtype=np.float64)
    center_true_px = np.asarray(gt.get("ball_center_true_px", []), dtype=np.float64)
    radius_true_px = np.asarray(gt.get("ball_radius_true_px", []), dtype=np.float64)

    n = min(
        len(frame_paths),
        int(times.shape[0]),
        int(rpm_true.shape[0]),
        int(axis_true.shape[0]),
        int(tvec_true_cm.shape[0]),
        int(center_true_px.shape[0]),
        int(radius_true_px.shape[0]),
    )
    if n <= 0:
        raise RuntimeError(f"Ground-truth arrays are inconsistent in {gt_pose_path}")

    runner = SessionRunner(settings=settings, realtime=False)
    runner.session_dir = session_dir
    runner.frames_dir = frames_dir

    shared_summary = synth.run_tracking_and_plots(
        test_dir=session_dir,
        dot_layout=runner.dot_layout,
        cam=runner.cam,
        ball=runner.ball_nominal,
        fps=float(settings["fps"]),
        rpm_true=float(np.mean(rpm_true[:n])) if n else float(settings["spin"]["rpm"]),
        axis_true=np.asarray(axis_true[n - 1], dtype=np.float64).reshape(3) if n else _parse_vec3(settings["spin"]["axis_cam"], unit=True),
        pose_method=str(settings["tracking"]["pose_method"]),
        omega_inst_window_s=0.0,
        omega_smooth_window_s=float(settings["estimators"]["velocity_window_s"]),
        dot_detection_mode=str(settings["tracking"]["dot_detection_mode"]),
        dot_tol=int(settings["tracking"]["dot_tol"]),
        dot_track_radius_px=float(settings["tracking"]["dot_track_radius_px"]),
        circle_compensate_mode=str(settings["tracking"]["circle_compensate_mode"]),
        pnp_max_rim_ratio=float(settings["tracking"]["pnp_max_rim_ratio"]),
        pnp_use_ransac=bool(settings["tracking"]["pnp_use_ransac"]),
        pnp_max_pred_err_px=float(settings["tracking"]["pnp_max_pred_err_px"]),
        spherelift_min_view_cos=float(settings["tracking"]["spherelift_min_view_cos"]),
        ortho_track_xy_rot_deg=int(settings["tracking"]["ortho_track_xy_rot_deg"]),
        overlay_fps=float(settings["fps"]),
        overlay_axis_mode=str(settings["tracking"]["overlay_axis_mode"]),
        overlay_estimator="causal",
        rpm_true_per_frame=np.asarray(rpm_true[:n], dtype=np.float64),
        axis_true_per_frame=np.asarray(axis_true[:n], dtype=np.float64),
        tvec_true_per_frame=np.asarray(tvec_true_cm[:n], dtype=np.float64),
        ball_center_true_px_per_frame=np.asarray(center_true_px[:n], dtype=np.float64),
        frames_subdir="frames",
    )
    runner._write_json(session_dir / "app_summary.json", shared_summary)
    migration_report = {
        "session_dir": str(session_dir),
        "frames_reprocessed": int(n),
        "spin_estimator": str(shared_summary.get("omega_filter_kind", "causal_vec_alpha_beta_hybrid")),
        "legacy_artifacts_archived": [],
    }
    (session_dir / "migration_report.json").write_text(json.dumps(migration_report, indent=2), encoding="utf-8")
    return migration_report


def migrate_recorded_output_root(out_root: Path | str) -> List[Dict[str, Any]]:
    """Reprocess every recorded-session directory in an output root."""
    out_root = Path(out_root).resolve()
    if not out_root.exists():
        raise FileNotFoundError(f"Missing output root {out_root}")
    reports: List[Dict[str, Any]] = []
    for session_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        try:
            reports.append(migrate_recorded_session(session_dir))
        except Exception as exc:
            reports.append({"session_dir": str(session_dir), "error": str(exc)})
    return reports
