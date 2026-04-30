#!/usr/bin/env python3
"""
Load per-case spin tables, standardise features, and build PyTorch data loaders.

The loader keeps the raw 3D marker trajectory and the normalised training
version side by side. This lets models combine data-driven features with
physics-derived features without losing access to physical units.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]
    WeightedRandomSampler = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


@dataclass(frozen=True)
class SpinCaseSample:
    """One dataset item returned before batching."""

    case_id: str
    split: str
    time_s: Any
    raw_inputs_11x39: Any
    inputs_11x39: Any
    targets_4: Any


def load_manifest(dataset_dir: Path) -> Dict[str, object]:
    """Load the dataset manifest JSON."""
    return json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))


def load_case_index(dataset_dir: Path) -> List[Dict[str, str]]:
    """Read the case-index CSV that maps case IDs to split folders."""
    rows: List[Dict[str, str]] = []
    with (dataset_dir / "case_index.csv").open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _read_case_table(case_csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one case CSV into time samples, marker coordinates, and targets."""
    with case_csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Case file is empty: {case_csv_path}")

    time_s = np.array([float(row["Time (s)"]) for row in rows], dtype=np.float32)
    point_columns = [name for name in reader.fieldnames if name not in {"Time (s)", "u_x", "u_y", "u_z", "RPM"}]  # type: ignore[arg-type]
    inputs = np.array([[float(row[name]) for name in point_columns] for row in rows], dtype=np.float32)
    target_first = rows[0]
    target = np.array(
        [
            float(target_first["u_x"]),
            float(target_first["u_y"]),
            float(target_first["u_z"]),
            float(target_first["RPM"]),
        ],
        dtype=np.float32,
    )
    return time_s, inputs, target


def transform_rpm_values(rpm_values: np.ndarray, rpm_transform: str) -> np.ndarray:
    """Apply the selected RPM target transform before standardisation."""
    key = str(rpm_transform).strip().lower()
    values = np.asarray(rpm_values, dtype=np.float32)
    if key == "raw":
        return values
    if key == "log":
        return np.log(np.clip(values, 1.0e-6, None)).astype(np.float32)
    raise ValueError(f"Unsupported rpm_transform: {rpm_transform}")


class SpinCaseTablesDataset(Dataset):
    """PyTorch-compatible dataset for structured spin case tables."""

    def __init__(
        self,
        dataset_dir: Path | str,
        split: str,
        *,
        standardize_inputs: bool = False,
        input_mean: Optional[np.ndarray] = None,
        input_std: Optional[np.ndarray] = None,
        standardize_rpm: bool = False,
        rpm_mean: Optional[float] = None,
        rpm_std: Optional[float] = None,
        rpm_transform: str = "raw",
        dtype: Any = None,
        max_cases: Optional[int] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = str(split)
        self.dtype = dtype if dtype is not None else (torch.float32 if TORCH_AVAILABLE else np.float32)
        self.manifest = load_manifest(self.dataset_dir)
        case_rows = load_case_index(self.dataset_dir)
        self.case_rows = [row for row in case_rows if row["split"] == self.split]
        if max_cases is not None:
            self.case_rows = self.case_rows[: max(0, int(max_cases))]
        self.standardize_inputs = bool(standardize_inputs)
        self.standardize_rpm = bool(standardize_rpm)
        self.rpm_transform = str(rpm_transform).strip().lower()
        self.input_mean = None if input_mean is None else np.asarray(input_mean, dtype=np.float32).reshape(1, -1)
        self.input_std = None if input_std is None else np.asarray(input_std, dtype=np.float32).reshape(1, -1)
        self.rpm_mean = None if rpm_mean is None else float(rpm_mean)
        self.rpm_std = None if rpm_std is None else float(rpm_std)

        if self.standardize_inputs and (self.input_mean is None or self.input_std is None):
            raise ValueError("standardize_inputs=True requires input_mean and input_std.")
        if self.standardize_rpm and (self.rpm_mean is None or self.rpm_std is None):
            raise ValueError("standardize_rpm=True requires rpm_mean and rpm_std.")

    def __len__(self) -> int:
        """Return the number of cases in the selected split."""
        return len(self.case_rows)

    def __getitem__(self, index: int) -> SpinCaseSample:
        """Load, optionally standardise, and return one case."""
        row = self.case_rows[index]
        case_csv_path = self.dataset_dir / row["relative_csv_path"]
        time_s, inputs_11x39, targets_4 = _read_case_table(case_csv_path)
        raw_inputs_11x39 = inputs_11x39.copy()

        if self.standardize_inputs:
            inputs_11x39 = (inputs_11x39 - self.input_mean) / np.maximum(self.input_std, 1.0e-8)
        if self.standardize_rpm:
            targets_4 = targets_4.copy()
            transformed_rpm = float(transform_rpm_values(np.asarray([targets_4[3]], dtype=np.float32), self.rpm_transform)[0])
            targets_4[3] = (transformed_rpm - self.rpm_mean) / max(self.rpm_std, 1.0e-8)

        if TORCH_AVAILABLE:
            time_value: Any = torch.tensor(time_s, dtype=self.dtype)
            raw_input_value: Any = torch.tensor(raw_inputs_11x39, dtype=self.dtype)
            input_value: Any = torch.tensor(inputs_11x39, dtype=self.dtype)
            target_value: Any = torch.tensor(targets_4, dtype=self.dtype)
        else:
            time_value = time_s.astype(np.float32, copy=False)
            raw_input_value = raw_inputs_11x39.astype(np.float32, copy=False)
            input_value = inputs_11x39.astype(np.float32, copy=False)
            target_value = targets_4.astype(np.float32, copy=False)

        return SpinCaseSample(
            case_id=row["case_id"],
            split=row["split"],
            time_s=time_value,
            raw_inputs_11x39=raw_input_value,
            inputs_11x39=input_value,
            targets_4=target_value,
        )


def collate_spin_case_samples(batch: Sequence[SpinCaseSample]) -> Dict[str, Any]:
    """Stack samples into the dictionary format consumed by training loops."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    case_ids = [sample.case_id for sample in batch]
    splits = [sample.split for sample in batch]

    if TORCH_AVAILABLE:
        time_s = torch.stack([sample.time_s for sample in batch], dim=0)
        raw_inputs_11x39 = torch.stack([sample.raw_inputs_11x39 for sample in batch], dim=0)
        inputs_11x39 = torch.stack([sample.inputs_11x39 for sample in batch], dim=0)
        targets_4 = torch.stack([sample.targets_4 for sample in batch], dim=0)
    else:
        time_s = np.stack([np.asarray(sample.time_s, dtype=np.float32) for sample in batch], axis=0)
        raw_inputs_11x39 = np.stack([np.asarray(sample.raw_inputs_11x39, dtype=np.float32) for sample in batch], axis=0)
        inputs_11x39 = np.stack([np.asarray(sample.inputs_11x39, dtype=np.float32) for sample in batch], axis=0)
        targets_4 = np.stack([np.asarray(sample.targets_4, dtype=np.float32) for sample in batch], axis=0)

    return {
        "case_id": case_ids,
        "split": splits,
        "time_s": time_s,
        "raw_inputs_11x39": raw_inputs_11x39,
        "inputs_11x39": inputs_11x39,
        "targets_4": targets_4,
    }


def compute_train_statistics(dataset_dir: Path | str) -> Dict[str, np.ndarray | float]:
    """Compute normalisation statistics from the training split only."""
    dataset_dir = Path(dataset_dir)
    case_rows = [row for row in load_case_index(dataset_dir) if row["split"] == "train"]
    all_inputs: List[np.ndarray] = []
    all_rpm: List[float] = []
    for row in case_rows:
        _, inputs_11x39, targets_4 = _read_case_table(dataset_dir / row["relative_csv_path"])
        all_inputs.append(inputs_11x39)
        all_rpm.append(float(targets_4[3]))
    x = np.concatenate(all_inputs, axis=0)
    rpm = np.asarray(all_rpm, dtype=np.float32)
    log_rpm = np.log(np.clip(rpm, 1.0e-6, None))
    stats: Dict[str, np.ndarray | float] = {
        "input_mean": np.mean(x, axis=0, dtype=np.float64).astype(np.float32),
        "input_std": np.std(x, axis=0, dtype=np.float64).astype(np.float32),
        "raw_rpm_mean": float(np.mean(rpm, dtype=np.float64)),
        "raw_rpm_std": float(np.std(rpm, dtype=np.float64)),
        "log_rpm_mean": float(np.mean(log_rpm, dtype=np.float64)),
        "log_rpm_std": float(np.std(log_rpm, dtype=np.float64)),
    }
    return stats


def create_split_loaders(
    dataset_dir: Path | str,
    *,
    batch_size: int = 16,
    standardize_inputs: bool = True,
    standardize_rpm: bool = True,
    num_workers: int = 0,
    split_limits: Optional[Dict[str, int]] = None,
    input_mean: Optional[np.ndarray] = None,
    input_std: Optional[np.ndarray] = None,
    rpm_mean: Optional[float] = None,
    rpm_std: Optional[float] = None,
    raw_rpm_mean: Optional[float] = None,
    raw_rpm_std: Optional[float] = None,
    log_rpm_mean: Optional[float] = None,
    log_rpm_std: Optional[float] = None,
    rpm_transform: str = "raw",
    train_weighted_sampling: bool = False,
    train_boundary_low_max: Optional[float] = None,
    train_boundary_high_min: Optional[float] = None,
    train_boundary_weight: float = 1.0,
) -> Tuple[Dict[str, DataLoader], Dict[str, np.ndarray | float]]:
    """Create DataLoaders for all splits and return active normalisation stats."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed in the current Python environment.")
    rpm_transform_key = str(rpm_transform).strip().lower()
    if input_mean is None or input_std is None or rpm_mean is None or rpm_std is None:
        stats = compute_train_statistics(dataset_dir)
    else:
        stats = {
            "input_mean": np.asarray(input_mean, dtype=np.float32),
            "input_std": np.asarray(input_std, dtype=np.float32),
            "raw_rpm_mean": float(raw_rpm_mean) if raw_rpm_mean is not None else (float(rpm_mean) if rpm_transform_key == "raw" else 0.0),
            "raw_rpm_std": float(raw_rpm_std) if raw_rpm_std is not None else (float(rpm_std) if rpm_transform_key == "raw" else 1.0),
            "log_rpm_mean": float(log_rpm_mean) if log_rpm_mean is not None else (float(rpm_mean) if rpm_transform_key == "log" else 0.0),
            "log_rpm_std": float(log_rpm_std) if log_rpm_std is not None else (float(rpm_std) if rpm_transform_key == "log" else 1.0),
        }
    if rpm_mean is None or rpm_std is None:
        if rpm_transform_key == "raw":
            active_rpm_mean = float(stats["raw_rpm_mean"])
            active_rpm_std = float(stats["raw_rpm_std"])
        elif rpm_transform_key == "log":
            active_rpm_mean = float(stats["log_rpm_mean"])
            active_rpm_std = float(stats["log_rpm_std"])
        else:
            raise ValueError(f"Unsupported rpm_transform: {rpm_transform}")
    else:
        active_rpm_mean = float(rpm_mean)
        active_rpm_std = float(rpm_std)
    stats["rpm_mean"] = active_rpm_mean
    stats["rpm_std"] = active_rpm_std
    stats["rpm_transform"] = rpm_transform_key
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test", "extrap_low", "extrap_high"):
        ds = SpinCaseTablesDataset(
            dataset_dir=dataset_dir,
            split=split,
            standardize_inputs=standardize_inputs,
            input_mean=stats["input_mean"] if standardize_inputs else None,
            input_std=stats["input_std"] if standardize_inputs else None,
            standardize_rpm=standardize_rpm,
            rpm_mean=active_rpm_mean if standardize_rpm else None,
            rpm_std=active_rpm_std if standardize_rpm else None,
            rpm_transform=rpm_transform_key,
            max_cases=None if split_limits is None else split_limits.get(split),
        )
        sampler = None
        shuffle = split == "train"
        if split == "train" and train_weighted_sampling:
            if WeightedRandomSampler is None:
                raise RuntimeError("WeightedRandomSampler is unavailable because PyTorch is not installed.")
            weights = np.ones(len(ds), dtype=np.float64)
            if train_boundary_weight > 1.0 and len(ds) > 0:
                rpm_values = np.asarray([float(row["RPM"]) for row in ds.case_rows], dtype=np.float64)
                mask = np.zeros(rpm_values.shape[0], dtype=bool)
                if train_boundary_low_max is not None:
                    mask |= rpm_values <= float(train_boundary_low_max)
                if train_boundary_high_min is not None:
                    mask |= rpm_values >= float(train_boundary_high_min)
                weights[mask] *= float(train_boundary_weight)
            sampler = WeightedRandomSampler(
                weights=torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(weights),
                replacement=True,
            )
            shuffle = False
        loaders[split] = DataLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=shuffle,
            sampler=sampler,
            num_workers=int(num_workers),
            collate_fn=collate_spin_case_samples,
        )
    return loaders, stats


def inspect_split_shapes(dataset_dir: Path | str) -> Dict[str, object]:
    stats = compute_train_statistics(dataset_dir)
    summary: Dict[str, object] = {
        "dataset_dir": str(dataset_dir),
        "torch_available": TORCH_AVAILABLE,
        "train_stats": {
            "input_mean_shape": list(np.asarray(stats["input_mean"]).shape),
            "input_std_shape": list(np.asarray(stats["input_std"]).shape),
            "rpm_mean": float(stats["rpm_mean"]),
            "rpm_std": float(stats["rpm_std"]),
        },
        "splits": {},
    }
    for split in ("train", "val", "test", "extrap_low", "extrap_high"):
        ds = SpinCaseTablesDataset(dataset_dir=dataset_dir, split=split)
        sample = ds[0]
        summary["splits"][split] = {
            "dataset_size": len(ds),
            "time_shape": list(np.asarray(sample.time_s).shape),
            "input_shape": list(np.asarray(sample.inputs_11x39).shape),
            "target_shape": list(np.asarray(sample.targets_4).shape),
            "first_case_id": sample.case_id,
        }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the per-case spin-table training loader.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("INDIVIDUAL PROJECT") / "synthetic" / "machine learning" / "out" / "dataset",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if TORCH_AVAILABLE:
        loaders, stats = create_split_loaders(args.dataset_dir, batch_size=int(args.batch_size))
        summary: Dict[str, object] = {
            "dataset_dir": str(args.dataset_dir),
            "batch_size": int(args.batch_size),
            "torch_available": True,
            "splits": {},
            "train_stats": {
                "input_mean_shape": list(np.asarray(stats["input_mean"]).shape),
                "input_std_shape": list(np.asarray(stats["input_std"]).shape),
                "rpm_mean": float(stats["rpm_mean"]),
                "rpm_std": float(stats["rpm_std"]),
            },
        }
        for split, loader in loaders.items():
            sample = next(iter(loader))
            summary["splits"][split] = {
                "dataset_size": len(loader.dataset),
                "time_shape": list(sample["time_s"].shape),
                "input_shape": list(sample["inputs_11x39"].shape),
                "target_shape": list(sample["targets_4"].shape),
                "first_case_id": sample["case_id"][0],
            }
    else:
        summary = inspect_split_shapes(args.dataset_dir)
        summary["batch_size"] = int(args.batch_size)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Load per-case spin tables, standardise features, and build PyTorch data loaders.
"""
