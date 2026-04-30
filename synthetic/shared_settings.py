"""
Central default settings for synthetic rendering, tracking, and app presets.

All entry points call this module before running so that GUI input, saved
presets, and command-line settings share the same defaults and validation
rules.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np


DEFAULT_PRESET_NAME = "current_defaults"


def _unit(v: Sequence[float], eps: float = 1.0e-12) -> np.ndarray:
    """Return a unit 3-vector, or zeros for a near-zero input."""
    arr = np.asarray(list(v), dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < eps:
        return np.zeros((3,), dtype=np.float64)
    return arr / n


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge an override dictionary into a deep-copied base."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def ensure_parent(path: Path) -> None:
    """Create the parent folder for a file path if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def clone_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy so presets can be edited without aliasing."""
    return copy.deepcopy(settings)


def parse_vec3(value: Sequence[float] | str, *, unit: bool = False) -> np.ndarray:
    """Parse a 3-vector from text or a sequence and optionally normalise it."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("Expected a 3-vector as 'x,y,z'.")
        arr = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    else:
        arr = np.asarray(list(value), dtype=np.float64).reshape(3)
    return _unit(arr) if unit else arr


def safe_float(value: Any, default: float) -> float:
    """Convert to a finite float, otherwise fall back to ``default``."""
    try:
        out = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def safe_int(value: Any, default: int) -> int:
    """Convert to a rounded integer, otherwise fall back to ``default``."""
    try:
        out = int(round(float(value)))
    except Exception:
        return int(default)
    return int(out)


def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dictionaries using dotted keys for summary CSV output."""
    flat: Dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, name))
        else:
            flat[name] = value
    return flat


def make_builtin_presets(default_output_root: Path | str) -> Dict[str, Dict[str, Any]]:
    """Create built-in reproducible app presets."""
    output_root = str(Path(default_output_root).resolve())
    return {
        DEFAULT_PRESET_NAME: {
            "preset_name": DEFAULT_PRESET_NAME,
            "session_name": "current_defaults_live",
            "fps": 60.0,
            "duration_s": 3.0,
            "continuous": False,
            "display": {
                "max_width_px": 960,
                "max_height_px": 540,
                "plot_refresh_hz": 10.0,
            },
            "camera": {
                "width_px": 1920,
                "height_px": 1080,
                "focal_px": 8000.0,
            },
            "ball": {
                "radius_px": 420,
                "radius_cm": 2.625,
                "dot_radius_cm": 0.12,
                "num_dots": 42,
                "base_bgr": [235, 235, 228],
                "supersample": 2,
            },
            "spin": {
                "rpm": 35.0,
                "axis_cam": [1.0, 0.0, 0.0],
            },
            "motion": {
                "position0_xy_m": [0.0, 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
                "gravity_m_s2": [0.0, 0.0, 0.0],
            },
            "estimators": {
                "filter_kind": "causal_vec_kalman",
                "velocity_window_s": 0.25,
            },
            "tracking": {
                "pose_method": "pnp",
                "dot_detection_mode": "geom_assign",
                "dot_tol": 10,
                "dot_track_radius_px": 0.0,
                "circle_compensate_mode": "none",
                "pnp_max_rim_ratio": 0.90,
                "pnp_use_ransac": False,
                "pnp_max_pred_err_px": 0.0,
                "spherelift_min_view_cos": 0.35,
                "ortho_track_xy_rot_deg": 0,
                "overlay_axis_mode": "3d",
                "show_dot_labels": False,
            },
            "record": {
                "enabled": False,
                "output_root": output_root,
                "save_preview_video": True,
                "save_live_overlay_video": True,
            },
        },
        "test_01_axis_z_rpm_30": {
            "preset_name": "test_01_axis_z_rpm_30",
            "session_name": "test_01_axis_z_rpm_30_live",
            "spin": {"axis_cam": [0.0, 0.0, 1.0], "rpm": 30.0},
        },
        "test_02_axis_x_rpm_35": {
            "preset_name": "test_02_axis_x_rpm_35",
            "session_name": "test_02_axis_x_rpm_35_live",
            "spin": {"axis_cam": [1.0, 0.0, 0.0], "rpm": 35.0},
        },
        "test_03_axis_y_rpm_40": {
            "preset_name": "test_03_axis_y_rpm_40",
            "session_name": "test_03_axis_y_rpm_40_live",
            "spin": {"axis_cam": [0.0, 1.0, 0.0], "rpm": 40.0},
        },
        "test_04_axis_diag_rpm_45": {
            "preset_name": "test_04_axis_diag_rpm_45",
            "session_name": "test_04_axis_diag_rpm_45_live",
            "spin": {"axis_cam": [1.0, 1.0, 1.0], "rpm": 45.0},
        },
        "test_05_axis_mixed_rpm_33": {
            "preset_name": "test_05_axis_mixed_rpm_33",
            "session_name": "test_05_axis_mixed_rpm_33_live",
            "spin": {"axis_cam": [1.0, -2.0, 0.5], "rpm": 33.0},
        },
    }


def load_presets(presets_path: Path, builtin_presets: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Load user presets and merge them onto the built-in preset definitions."""
    if not presets_path.exists():
        save_presets(presets_path, builtin_presets)
        return clone_settings(builtin_presets)
    try:
        data = json.loads(presets_path.read_text(encoding="utf-8"))
    except Exception:
        save_presets(presets_path, builtin_presets)
        return clone_settings(builtin_presets)
    if not isinstance(data, dict):
        save_presets(presets_path, builtin_presets)
        return clone_settings(builtin_presets)
    merged = clone_settings(builtin_presets)
    for key, value in data.items():
        if isinstance(value, dict):
            base = merged.get(key, builtin_presets.get(DEFAULT_PRESET_NAME, {}))
            merged[key] = deep_merge(base if isinstance(base, dict) else {}, value)
    return merged


def save_presets(presets_path: Path, presets: Dict[str, Dict[str, Any]]) -> None:
    """Write presets to disk as formatted JSON."""
    ensure_parent(presets_path)
    presets_path.write_text(json.dumps(presets, indent=2), encoding="utf-8")


def reset_builtin_presets(presets_path: Path, builtin_presets: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Replace the preset file with built-in defaults and return a copy."""
    save_presets(presets_path, builtin_presets)
    return clone_settings(builtin_presets)


def get_preset(
    name: str,
    *,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
    presets_path: Optional[Path] = None,
    builtin_presets: Optional[Dict[str, Dict[str, Any]]] = None,
    default_preset_name: str = DEFAULT_PRESET_NAME,
) -> Dict[str, Any]:
    """Return a selected preset merged on top of the default preset."""
    if presets is None:
        if presets_path is None or builtin_presets is None:
            raise ValueError("presets_path and builtin_presets are required when presets is not provided.")
        store = load_presets(presets_path, builtin_presets)
    else:
        store = presets
    if name not in store:
        name = default_preset_name
    base = store.get(default_preset_name, {})
    return deep_merge(base, store[name])


def normalize_settings(
    settings: Dict[str, Any],
    *,
    builtin_presets: Dict[str, Dict[str, Any]],
    default_output_root: Path | str,
    default_preset_name: str = DEFAULT_PRESET_NAME,
) -> Dict[str, Any]:
    """Validate settings and clamp values to safe, runnable ranges."""
    preset_name = str(settings.get("preset_name", default_preset_name))
    defaults = get_preset(default_preset_name, presets=builtin_presets, default_preset_name=default_preset_name)
    out = deep_merge(defaults, settings)
    out["preset_name"] = preset_name
    out["mode"] = "constant"
    out["fps"] = max(1.0, safe_float(out["fps"], 60.0))
    out["duration_s"] = max(0.1, safe_float(out["duration_s"], 3.0))
    out["continuous"] = bool(out.get("continuous", False))
    out["session_name"] = str(out.get("session_name", "live_session")).strip() or "live_session"
    out["camera"]["width_px"] = max(64, safe_int(out["camera"]["width_px"], 1920))
    out["camera"]["height_px"] = max(64, safe_int(out["camera"]["height_px"], 1080))
    out["camera"]["focal_px"] = max(50.0, safe_float(out["camera"]["focal_px"], 8000.0))
    out["ball"]["radius_px"] = max(10, safe_int(out["ball"]["radius_px"], 420))
    out["ball"]["radius_cm"] = max(0.1, safe_float(out["ball"]["radius_cm"], 2.625))
    out["ball"]["dot_radius_cm"] = max(0.01, safe_float(out["ball"]["dot_radius_cm"], 0.12))
    out["ball"]["num_dots"] = int(np.clip(safe_int(out["ball"]["num_dots"], 42), 0, 42))
    out["ball"]["supersample"] = max(1, safe_int(out["ball"]["supersample"], 2))
    out["ball"]["base_bgr"] = [int(np.clip(int(v), 0, 255)) for v in list(out["ball"]["base_bgr"])[:3]]
    out["spin"]["rpm"] = safe_float(out["spin"]["rpm"], 35.0)
    out["spin"]["axis_cam"] = parse_vec3(out["spin"]["axis_cam"], unit=True).tolist()
    out["motion"]["position0_xy_m"] = parse_vec3([out["motion"]["position0_xy_m"][0], out["motion"]["position0_xy_m"][1], 0.0], unit=False)[:2].tolist()
    out["motion"]["velocity_m_s"] = parse_vec3(out["motion"]["velocity_m_s"], unit=False).tolist()
    out["motion"]["gravity_m_s2"] = parse_vec3(out["motion"].get("gravity_m_s2", [0.0, 0.0, 0.0]), unit=False).tolist()
    out["estimators"] = {
        "filter_kind": "causal_vec_kalman",
        "velocity_window_s": max(
            0.05,
            safe_float(
                out.get("estimators", {}).get(
                    "velocity_window_s",
                    out.get("estimators", {}).get("omega_smooth_window_s", 0.25),
                ),
                0.25,
            ),
        ),
    }
    out["tracking"]["pose_method"] = str(out["tracking"]["pose_method"]).strip().lower()
    if out["tracking"]["pose_method"] not in {"pnp", "spherelift", "ortho_track"}:
        raise ValueError("pose_method must be 'pnp', 'spherelift', or 'ortho_track'.")
    out["tracking"]["dot_detection_mode"] = str(out["tracking"]["dot_detection_mode"]).strip().lower()
    if out["tracking"]["dot_detection_mode"] not in {"bgr_threshold", "blob_assign", "blob", "geom_assign"}:
        raise ValueError("dot_detection_mode must be 'bgr_threshold', 'blob_assign', 'blob', or 'geom_assign'.")
    out["tracking"]["dot_tol"] = max(1, safe_int(out["tracking"]["dot_tol"], 10))
    out["tracking"]["dot_track_radius_px"] = max(0.0, safe_float(out["tracking"]["dot_track_radius_px"], 0.0))
    out["tracking"]["circle_compensate_mode"] = str(out["tracking"]["circle_compensate_mode"]).strip().lower()
    if out["tracking"]["circle_compensate_mode"] not in {"none", "truth", "detected_ref"}:
        raise ValueError("circle_compensate_mode must be 'none', 'truth', or 'detected_ref'.")
    out["tracking"]["pnp_max_rim_ratio"] = float(np.clip(safe_float(out["tracking"]["pnp_max_rim_ratio"], 0.90), 0.1, 1.0))
    out["tracking"]["pnp_use_ransac"] = bool(out["tracking"].get("pnp_use_ransac", False))
    out["tracking"]["pnp_max_pred_err_px"] = max(0.0, safe_float(out["tracking"]["pnp_max_pred_err_px"], 0.0))
    out["tracking"]["spherelift_min_view_cos"] = float(np.clip(safe_float(out["tracking"]["spherelift_min_view_cos"], 0.35), 0.0, 1.0))
    out["tracking"]["ortho_track_xy_rot_deg"] = int(out["tracking"].get("ortho_track_xy_rot_deg", 0))
    if out["tracking"]["ortho_track_xy_rot_deg"] not in {0, 90, 180, 270}:
        raise ValueError("ortho_track_xy_rot_deg must be one of {0,90,180,270}.")
    out["tracking"]["overlay_axis_mode"] = str(out["tracking"].get("overlay_axis_mode", "3d")).strip().lower()
    if out["tracking"]["overlay_axis_mode"] not in {"2d", "3d"}:
        out["tracking"]["overlay_axis_mode"] = "3d"
    out["tracking"]["show_dot_labels"] = bool(out["tracking"].get("show_dot_labels", False))
    out["display"]["max_width_px"] = max(320, safe_int(out["display"]["max_width_px"], 960))
    out["display"]["max_height_px"] = max(240, safe_int(out["display"]["max_height_px"], 540))
    out["display"]["plot_refresh_hz"] = max(1.0, safe_float(out["display"]["plot_refresh_hz"], 10.0))
    out["record"]["enabled"] = bool(out["record"].get("enabled", False))
    out["record"]["output_root"] = str(Path(out["record"].get("output_root", default_output_root)).resolve())
    out["record"]["save_preview_video"] = bool(out["record"].get("save_preview_video", True))
    out["record"]["save_live_overlay_video"] = bool(out["record"].get("save_live_overlay_video", True))
    return out


def normalize_runtime_settings(
    settings: Dict[str, Any],
    *,
    default_output_root: Path | str,
    builtin_presets: Optional[Dict[str, Dict[str, Any]]] = None,
    default_preset_name: str = DEFAULT_PRESET_NAME,
) -> Dict[str, Any]:
    """Convenience wrapper used by scripts that do not manage presets directly."""
    presets = builtin_presets if builtin_presets is not None else make_builtin_presets(default_output_root)
    return normalize_settings(
        settings,
        builtin_presets=presets,
        default_output_root=default_output_root,
        default_preset_name=default_preset_name,
    )
