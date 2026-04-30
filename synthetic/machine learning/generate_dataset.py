#!/usr/bin/env python3
"""
Generate clean structured spin case-table datasets for machine learning.

Each case is a short time series of 3D marker coordinates generated from a
known initial orientation, spin axis, and RPM. The CSV files are then used to
train a model that infers spin parameters directly from marker motion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import sys

SYNTHETIC_DIR = Path(__file__).resolve().parents[1]
if str(SYNTHETIC_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTHETIC_DIR))

import generate_synthetic_3d as synth


@dataclass(frozen=True)
class CaseSpec:
    """Single ML sample specification before it is expanded into a CSV table."""

    case_id: str
    split: str
    rpm: float
    axis_unit: np.ndarray
    quat_wb0: np.ndarray


def _unit(v: Sequence[float], eps: float = 1.0e-12) -> np.ndarray:
    """Normalise a vector and reject zero-length directions."""
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < eps:
        raise ValueError("Zero-length vector.")
    return arr / norm


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Sample a random spin-axis direction on the unit sphere."""
    return _unit(rng.normal(size=3))


def _random_quaternion_wxyz(rng: np.random.Generator) -> np.ndarray:
    """Sample a random initial orientation as a unit quaternion."""
    u1, u2, u3 = rng.random(3)
    qx = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    qy = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    qz = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    qw = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1.0e-12)
    if q[0] < 0.0:
        q *= -1.0
    return q


def _quat_wxyz_to_rotmat(q_wxyz: Sequence[float]) -> np.ndarray:
    """Convert a ``w,x,y,z`` quaternion into a 3x3 rotation matrix."""
    qw, qx, qy, qz = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1.0e-12:
        raise ValueError("Quaternion norm is zero.")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _time_samples(duration_s: float, sample_count: Optional[int] = None, time_step_s: Optional[float] = None) -> np.ndarray:
    """Create uniformly spaced sample times for each ML case."""
    if time_step_s is not None:
        time_step_s = float(time_step_s)
        if time_step_s <= 0.0:
            raise ValueError("time_step_s must be positive.")
        duration_s = float(duration_s)
        approx_steps = int(round(duration_s / time_step_s))
        times = np.arange(approx_steps + 1, dtype=np.float64) * time_step_s
        times[-1] = duration_s
        return times
    if sample_count is None:
        raise ValueError("Either sample_count or time_step_s must be provided.")
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2.")
    return np.linspace(0.0, float(duration_s), int(sample_count), dtype=np.float64)


def _format_f(value: float) -> str:
    return f"{float(value):.10f}"


def _make_case_specs(
    *,
    split: str,
    count: int,
    rpm_min: float,
    rpm_max: float,
    start_index: int,
    rng: np.random.Generator,
) -> Tuple[List[CaseSpec], int]:
    """Generate random case specifications for one split."""
    cases: List[CaseSpec] = []
    case_index = int(start_index)
    for _ in range(int(count)):
        case_index += 1
        cases.append(
            CaseSpec(
                case_id=f"{split}_case_{case_index:05d}",
                split=split,
                rpm=float(rng.uniform(float(rpm_min), float(rpm_max))),
                axis_unit=_random_unit_vector(rng),
                quat_wb0=_random_quaternion_wxyz(rng),
            )
        )
    return cases, case_index


def _column_names(num_points: int) -> List[str]:
    """Return CSV column names for marker coordinates and target labels."""
    header = ["Time (s)"]
    for point_idx in range(1, int(num_points) + 1):
        header.extend([f"Point {point_idx} X", f"Point {point_idx} Y", f"Point {point_idx} Z"])
    header.extend(["u_x", "u_y", "u_z", "RPM"])
    return header


def _rows_for_case(case: CaseSpec, body_points: np.ndarray, times: np.ndarray) -> List[List[str]]:
    """Expand a case specification into per-time-step table rows."""
    rows: List[List[str]] = []
    R_wb0 = _quat_wxyz_to_rotmat(case.quat_wb0)
    omega_rad_s = float(case.rpm) * 2.0 * math.pi / 60.0
    for t_s in times:
        R_wb_t = synth._rodrigues(case.axis_unit, omega_rad_s * float(t_s)) @ R_wb0
        pts_w = (R_wb_t @ body_points.T).T
        row = [_format_f(t_s)]
        for point in pts_w:
            row.extend([_format_f(point[0]), _format_f(point[1]), _format_f(point[2])])
        row.extend(
            [
                _format_f(case.axis_unit[0]),
                _format_f(case.axis_unit[1]),
                _format_f(case.axis_unit[2]),
                _format_f(case.rpm),
            ]
        )
        rows.append(row)
    return rows


def _write_case_table(
    *,
    path: Path,
    case: CaseSpec,
    body_points: np.ndarray,
    times: np.ndarray,
    num_points: int,
) -> None:
    """Write one case CSV containing marker trajectories and labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_column_names(num_points=int(num_points)))
        writer.writerows(_rows_for_case(case, body_points=body_points, times=times))


def _write_body_layout(path: Path, dots: Sequence[synth.DotSpec]) -> None:
    """Write the fixed body-frame marker layout used by all cases."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Point", "X", "Y", "Z"])
        for point_idx, dot in enumerate(dots, start=1):
            writer.writerow([point_idx, _format_f(dot.pos_cm[0]), _format_f(dot.pos_cm[1]), _format_f(dot.pos_cm[2])])


def _write_case_index(path: Path, cases: Sequence[CaseSpec]) -> None:
    """Write metadata linking each generated case to its split and labels."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "split", "u_x", "u_y", "u_z", "RPM", "q_w", "q_x", "q_y", "q_z", "relative_csv_path"])
        for case in cases:
            writer.writerow(
                [
                    case.case_id,
                    case.split,
                    _format_f(case.axis_unit[0]),
                    _format_f(case.axis_unit[1]),
                    _format_f(case.axis_unit[2]),
                    _format_f(case.rpm),
                    _format_f(case.quat_wb0[0]),
                    _format_f(case.quat_wb0[1]),
                    _format_f(case.quat_wb0[2]),
                    _format_f(case.quat_wb0[3]),
                    str(Path(case.split) / f"{case.case_id}.csv"),
                ]
            )


def generate_dataset(
    *,
    out_dir: Path,
    num_points: int,
    duration_s: float,
    sample_count: Optional[int],
    time_step_s: Optional[float],
    train_count: int,
    val_count: int,
    test_count: int,
    low_extrap_count: int,
    high_extrap_count: int,
    main_rpm_min: float,
    main_rpm_max: float,
    low_rpm_min: float,
    low_rpm_max: float,
    high_rpm_min: float,
    high_rpm_max: float,
    seed: int,
) -> Dict[str, object]:
    """Generate all split folders, manifest files, and case CSV tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    dots = synth.build_dot_layout(radius_cm=1.0, num_dots=int(num_points))
    body_points = np.array([dot.pos_cm for dot in dots], dtype=np.float64).reshape(int(num_points), 3)
    times = _time_samples(
        duration_s=float(duration_s),
        sample_count=None if sample_count is None else int(sample_count),
        time_step_s=None if time_step_s is None else float(time_step_s),
    )

    case_index = 0
    train_cases, case_index = _make_case_specs(
        split="train",
        count=int(train_count),
        rpm_min=float(main_rpm_min),
        rpm_max=float(main_rpm_max),
        start_index=case_index,
        rng=rng,
    )
    val_cases, case_index = _make_case_specs(
        split="val",
        count=int(val_count),
        rpm_min=float(main_rpm_min),
        rpm_max=float(main_rpm_max),
        start_index=case_index,
        rng=rng,
    )
    test_cases, case_index = _make_case_specs(
        split="test",
        count=int(test_count),
        rpm_min=float(main_rpm_min),
        rpm_max=float(main_rpm_max),
        start_index=case_index,
        rng=rng,
    )
    low_cases, case_index = _make_case_specs(
        split="extrap_low",
        count=int(low_extrap_count),
        rpm_min=float(low_rpm_min),
        rpm_max=float(low_rpm_max),
        start_index=case_index,
        rng=rng,
    )
    high_cases, case_index = _make_case_specs(
        split="extrap_high",
        count=int(high_extrap_count),
        rpm_min=float(high_rpm_min),
        rpm_max=float(high_rpm_max),
        start_index=case_index,
        rng=rng,
    )
    all_cases = [*train_cases, *val_cases, *test_cases, *low_cases, *high_cases]

    for case in all_cases:
        _write_case_table(
            path=out_dir / case.split / f"{case.case_id}.csv",
            case=case,
            body_points=body_points,
            times=times,
            num_points=int(num_points),
        )

    _write_body_layout(out_dir / "body_layout.csv", dots)
    _write_case_index(out_dir / "case_index.csv", all_cases)

    manifest = {
        "dataset_kind": "spin_only_case_tables_dataset",
        "description": (
            "One CSV table per case. Each table has one row per sampled time, 'Time (s)' as the first column, "
            "13 point-coordinate triplets across the row, and the same target columns (u_x, u_y, u_z, RPM) repeated for each row."
        ),
        "num_points": int(num_points),
        "time_rows_per_case": int(len(times)),
        "input_shape_per_case": [int(len(times)), 1 + int(num_points) * 3],
        "output_definition": ["u_x", "u_y", "u_z", "RPM"],
        "duration_s": float(duration_s),
        "time_step_s": float(times[1] - times[0]) if len(times) >= 2 else None,
        "sample_times_s": [float(t) for t in times.tolist()],
        "splits": {
            "train": int(train_count),
            "val": int(val_count),
            "test": int(test_count),
            "extrap_low": int(low_extrap_count),
            "extrap_high": int(high_extrap_count),
        },
        "rpm_ranges": {
            "main_in_range": [float(main_rpm_min), float(main_rpm_max)],
            "extrap_low": [float(low_rpm_min), float(low_rpm_max)],
            "extrap_high": [float(high_rpm_min), float(high_rpm_max)],
        },
        "geometry": {
            "sphere_radius_unit": 1.0,
            "origin_definition": "centre of mass of the ball",
            "coordinate_constraint": "all point coordinates lie on the unit sphere x^2 + y^2 + z^2 = 1",
        },
        "seed": int(seed),
        "files": {
            "body_layout": "body_layout.csv",
            "case_index": "case_index.csv",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse command-line options for dataset generation."""
    parser = argparse.ArgumentParser(description="Generate the per-case spin dataset tables.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("INDIVIDUAL PROJECT") / "synthetic" / "machine learning" / "out" / "dataset",
    )
    parser.add_argument("--num-points", type=int, default=13)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--sample-count", type=int, default=11)
    parser.add_argument("--time-step-s", type=float, default=None)
    parser.add_argument("--train-count", type=int, default=8000)
    parser.add_argument("--val-count", type=int, default=1000)
    parser.add_argument("--test-count", type=int, default=1000)
    parser.add_argument("--low-extrap-count", type=int, default=300)
    parser.add_argument("--high-extrap-count", type=int, default=300)
    parser.add_argument("--main-rpm-min", type=float, default=100.0)
    parser.add_argument("--main-rpm-max", type=float, default=1800.0)
    parser.add_argument("--low-rpm-min", type=float, default=30.0)
    parser.add_argument("--low-rpm-max", type=float, default=99.0)
    parser.add_argument("--high-rpm-min", type=float, default=1801.0)
    parser.add_argument("--high-rpm-max", type=float, default=2500.0)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> int:
    """Command-line entry point for dataset generation."""
    args = parse_args()
    manifest = generate_dataset(
        out_dir=args.out_dir,
        num_points=int(args.num_points),
        duration_s=float(args.duration_s),
        sample_count=int(args.sample_count),
        time_step_s=args.time_step_s,
        train_count=int(args.train_count),
        val_count=int(args.val_count),
        test_count=int(args.test_count),
        low_extrap_count=int(args.low_extrap_count),
        high_extrap_count=int(args.high_extrap_count),
        main_rpm_min=float(args.main_rpm_min),
        main_rpm_max=float(args.main_rpm_max),
        low_rpm_min=float(args.low_rpm_min),
        low_rpm_max=float(args.low_rpm_max),
        high_rpm_min=float(args.high_rpm_min),
        high_rpm_max=float(args.high_rpm_max),
        seed=int(args.seed),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Generate clean structured spin case-table datasets for machine learning.
"""
