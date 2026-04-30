"""
Utilities for writing frames, videos, plots, and metadata from render sessions.

The helpers here are renderer-agnostic: they provide video-writer fallbacks,
safe output-folder cleanup, synthetic ball shading, optional texture mapping,
and overlay drawing primitives used by both the command-line renderer and the
live app.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

def _unit(v: np.ndarray) -> np.ndarray:
    """Return a unit vector, leaving near-zero vectors unchanged."""
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        return arr.copy()
    return arr / n


def open_video_writer(path_mp4: Path, fps: float, size_wh: tuple[int, int]) -> Optional[cv2.VideoWriter]:
    """Open a video writer and return only the writer object."""
    writer, _ = open_video_writer_with_path(path_mp4, fps, size_wh)
    return writer


def open_video_writer_with_path(path_mp4: Path, fps: float, size_wh: tuple[int, int]) -> tuple[Optional[cv2.VideoWriter], Optional[Path]]:
    """Open MP4 output, falling back to MJPG AVI if MP4 is unavailable."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path_mp4), fourcc, float(fps), size_wh)
    if writer.isOpened():
        return writer, path_mp4
    writer.release()
    path_avi = path_mp4.with_suffix(".avi")
    writer = cv2.VideoWriter(str(path_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), size_wh)
    if writer.isOpened():
        return writer, path_avi
    writer.release()
    return None, None


def safe_rmtree(path: Path) -> None:
    """Remove a file/folder tree while tolerating transient cleanup failures."""
    if not path.exists():
        return
    if not path.is_dir():
        path.unlink(missing_ok=True)
        return
    for child in path.glob("**/*"):
        try:
            if child.is_file() or child.is_symlink():
                child.unlink(missing_ok=True)
        except Exception:
            pass
    for child in sorted(path.glob("**/*"), key=lambda item: len(str(item)), reverse=True):
        try:
            if child.is_dir():
                child.rmdir()
        except Exception:
            pass
    try:
        path.rmdir()
    except Exception:
        shutil.rmtree(path, ignore_errors=True)


def draw_cross(img: np.ndarray, cx: int, cy: int, size: int, color: Tuple[int, int, int], thickness: int) -> None:
    """Draw an anti-aliased cross marker centred on a pixel coordinate."""
    cv2.line(img, (cx - size, cy - size), (cx + size, cy + size), color, thickness, lineType=cv2.LINE_AA)
    cv2.line(img, (cx - size, cy + size), (cx + size, cy - size), color, thickness, lineType=cv2.LINE_AA)


def render_dynamic_ball_base(
    cam: Any,
    center_px: Tuple[float, float],
    radius_px: float,
    base_bgr: Tuple[int, int, int],
    supersample: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a shaded sphere-like ball disc and binary silhouette mask."""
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

    light = _unit(np.array([-0.35, -0.25, 0.90], dtype=np.float64))
    view = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    half = _unit(light + view)
    ndotl = np.clip((n @ light).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    ndoth = np.clip((n @ half).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    shade = np.clip(0.35 + 0.65 * ndotl + 0.20 * (ndoth**50.0), 0.0, 1.0)

    patch = np.full((y2 - y1, x2 - x1, 3), 18, dtype=np.float64)
    base = np.array(base_bgr, dtype=np.float64)
    for channel in range(3):
        patch[..., channel] = np.where(inside, base[channel] * shade, patch[..., channel])
    img[y1:y2, x1:x2] = np.clip(patch, 0.0, 255.0).astype(np.uint8)
    mask[y1:y2, x1:x2] = (inside.astype(np.uint8) * 255).astype(np.uint8)

    if ss == 1:
        return img, mask
    return (
        cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
        cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
    )


def _bilinear_sample_map(texture_bgr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample a BGR texture at floating-point UV coordinates."""
    tex = np.asarray(texture_bgr, dtype=np.float64)
    if tex.ndim != 3 or tex.shape[2] != 3:
        raise ValueError("texture_bgr must have shape (H,W,3).")
    h, w = tex.shape[:2]
    uu = np.mod(np.asarray(u, dtype=np.float64), float(w))
    vv = np.clip(np.asarray(v, dtype=np.float64), 0.0, float(h - 1))
    x0 = np.floor(uu).astype(np.int32)
    y0 = np.floor(vv).astype(np.int32)
    x1 = (x0 + 1) % int(w)
    y1 = np.clip(y0 + 1, 0, int(h - 1))
    wx = (uu - x0).reshape(-1, 1)
    wy = (vv - y0).reshape(-1, 1)
    c00 = tex[y0, x0, :]
    c01 = tex[y0, x1, :]
    c10 = tex[y1, x0, :]
    c11 = tex[y1, x1, :]
    c0 = c00 * (1.0 - wx) + c01 * wx
    c1 = c10 * (1.0 - wx) + c11 * wx
    return c0 * (1.0 - wy) + c1 * wy


def render_textured_ball(
    cam: Any,
    center_px: Tuple[float, float],
    radius_px: float,
    base_bgr: Tuple[int, int, int],
    R_cb: np.ndarray,
    texture_bgr: np.ndarray,
    supersample: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a shaded ball using a rotating texture map for surface detail."""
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

    light = _unit(np.array([-0.35, -0.25, 0.90], dtype=np.float64))
    view = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    half = _unit(light + view)
    ndotl = np.clip((n @ light).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    ndoth = np.clip((n @ half).reshape(y2 - y1, x2 - x1), 0.0, 1.0)
    shade = np.clip(0.35 + 0.65 * ndotl + 0.18 * (ndoth**45.0), 0.0, 1.0)

    n_flat = n[inside].reshape(-1, 3)
    R = np.asarray(R_cb, dtype=np.float64).reshape(3, 3)
    n_ball = (R.T @ n_flat.T).T
    n_ball = n_ball / np.maximum(1.0e-12, np.linalg.norm(n_ball, axis=1, keepdims=True))
    lon = np.arctan2(n_ball[:, 0], n_ball[:, 2])
    lat = np.arcsin(np.clip(n_ball[:, 1], -1.0, 1.0))
    tex_h, tex_w = texture_bgr.shape[:2]
    u = (lon / (2.0 * math.pi) + 0.5) * float(tex_w - 1)
    v = (0.5 - lat / math.pi) * float(tex_h - 1)
    tex_rgb = _bilinear_sample_map(texture_bgr, u, v)

    patch = np.full((y2 - y1, x2 - x1, 3), 18.0, dtype=np.float64)
    shaded = tex_rgb * shade[inside].reshape(-1, 1)
    base = np.asarray(base_bgr, dtype=np.float64).reshape(1, 3)
    shaded = 0.92 * shaded + 0.08 * base
    patch[inside] = np.clip(shaded, 0.0, 255.0)
    img[y1:y2, x1:x2] = patch.astype(np.uint8)
    mask[y1:y2, x1:x2] = (inside.astype(np.uint8) * 255).astype(np.uint8)

    if ss == 1:
        return img, mask
    return (
        cv2.resize(img, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_AREA),
        cv2.resize(mask, (int(cam.width_px), int(cam.height_px)), interpolation=cv2.INTER_NEAREST),
    )


def draw_axis_indicator_2d(
    img: np.ndarray,
    center_xy: Tuple[float, float],
    radius_px: float,
    axis_u: np.ndarray,
    color: Tuple[int, int, int],
    label: str,
) -> None:
    """Draw a projected 2D arrow showing a camera-frame axis direction."""
    a = _unit(np.asarray(axis_u, dtype=np.float64).reshape(3))
    cx, cy = float(center_xy[0]), float(center_xy[1])
    dx, dy = float(a[0]), float(a[1])
    n2 = math.hypot(dx, dy)
    if n2 < 1e-9:
        cxi, cyi = int(round(cx)), int(round(cy))
        radius = max(12, int(round(float(radius_px) * 0.22)))
        cv2.circle(img, (cxi, cyi), radius, color, 2, lineType=cv2.LINE_AA)
        if float(a[2]) >= 0.0:
            draw_cross(img, cxi, cyi, max(3, int(round(radius * 0.45))), color, 2)
            suffix = "+Z"
        else:
            cv2.circle(img, (cxi, cyi), max(2, int(round(radius * 0.25))), color, -1, lineType=cv2.LINE_AA)
            suffix = "-Z"
        cv2.putText(img, f"{label}({suffix})", (cxi + radius + 6, cyi - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, lineType=cv2.LINE_AA)
        return
    dx /= n2
    dy /= n2
    line_len = float(radius_px) * 1.25
    p_plus = (int(round(cx + dx * line_len)), int(round(cy + dy * line_len)))
    p0 = (int(round(cx)), int(round(cy)))
    p_minus = (int(round(cx - dx * line_len)), int(round(cy - dy * line_len)))
    cv2.line(img, p_minus, p_plus, color, 2, lineType=cv2.LINE_AA)
    cv2.arrowedLine(img, p0, p_plus, color, 2, cv2.LINE_AA, 0, 0.18)
    cv2.circle(img, p_minus, 6, color, 2, lineType=cv2.LINE_AA)
    cv2.putText(img, label, (p_plus[0] + 6, p_plus[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, lineType=cv2.LINE_AA)


def draw_frame_axes_legend(
    img: np.ndarray,
    anchor_xy: Optional[Tuple[int, int]] = None,
    avoid_ball_center_px: Optional[Sequence[float]] = None,
) -> None:
    """Draw a small camera-frame legend explaining image-axis directions."""
    if anchor_xy is None:
        x0, y0 = 35, 130
        if avoid_ball_center_px is not None:
            h, w = img.shape[:2]
            cx, cy = float(avoid_ball_center_px[0]), float(avoid_ball_center_px[1])
            if cx < 0.35 * float(w) and cy < 0.35 * float(h):
                x0, y0 = w - 250, 130
    else:
        x0, y0 = int(anchor_xy[0]), int(anchor_xy[1])
    line_len = 55
    cv2.rectangle(img, (x0 - 15, y0 - 75), (x0 + 260, y0 + 35), (0, 0, 0), -1)
    cv2.rectangle(img, (x0 - 15, y0 - 75), (x0 + 260, y0 + 35), (255, 255, 255), 1)
    cv2.arrowedLine(img, (x0, y0), (x0 + line_len, y0), (0, 0, 255), 2, tipLength=0.22)
    cv2.arrowedLine(img, (x0, y0), (x0, y0 + line_len), (0, 255, 0), 2, tipLength=0.22)
    cv2.circle(img, (x0, y0), 9, (255, 0, 0), 2, lineType=cv2.LINE_AA)
    draw_cross(img, x0, y0, 5, (255, 0, 0), 2)
    cv2.putText(img, "+X", (x0 + line_len + 6, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "+Y", (x0 - 8, y0 + line_len + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "+Z", (x0 + 16, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "Image: +u->  +v down", (x0 + 70, y0 - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.putText(img, "Cam: +X right, +Y down, +Z forward", (x0 + 70, y0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.putText(img, "Spin: right-hand rule about +axis", (x0 + 70, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, lineType=cv2.LINE_AA)
