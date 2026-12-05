"""Dataset loading, corruption auditing, patient-level splitting, and 1->3 channel preprocessing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from tqdm import tqdm

from src import ensure_dir

logger = logging.getLogger(__name__)


def resolve_image_path(row: pd.Series, image_dir: Path, path_col: str | None, id_col: str, ext: str) -> Path:
    """Resolve absolute/relative path to an image from dataframe columns."""
    if path_col and path_col in row and pd.notna(row[path_col]):
        candidate = Path(str(row[path_col]))
        if candidate.is_absolute() or candidate.exists():
            return candidate
        return image_dir / candidate
    img_id = str(row[id_col])
    if Path(img_id).suffix:
        return image_dir / img_id
    return image_dir / f"{img_id}{ext}"


def load_medical_image_rgb(path: str | Path) -> np.ndarray:
    """Load a DICOM or standard raster image and convert 1-channel grayscale to 3-channel uint8 RGB.

    Applies DICOM RescaleSlope/RescaleIntercept and MONOCHROME1 polarity correction
    when applicable, then scales intensities robustly to [0, 255] uint8.
    """
    p = Path(path)
    if p.suffix.lower() == ".dcm":
        ds = pydicom.dcmread(str(p))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        # Robust percentile clipping prevents single hot pixels from crushing contrast
        lo, hi = np.percentile(arr, (0.5, 99.5))
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            arr = np.zeros_like(arr, dtype=np.float32)
        gray_u8 = (arr * 255.0).round().astype(np.uint8)
        if gray_u8.ndim == 2:
            return np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
        if gray_u8.ndim == 3 and gray_u8.shape[-1] == 1:
            return np.repeat(gray_u8, 3, axis=-1)
        return gray_u8[..., :3]

    with Image.open(p) as im:
        rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def _check_image_readable(path: Path) -> tuple[bool, str | None]:
    """Verify that an image file exists and can be decoded without error."""
    if not path.exists():
        return False, "file_not_found"
    try:
        if path.suffix.lower() == ".dcm":
            ds = pydicom.dcmread(str(path), force=False)
            _ = ds.pixel_array
        else:
            with Image.open(path) as im:
                im.verify()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _extract_dicom_subgroup(path: Path, subgroup_col: str) -> str:
    """Attempt to read a clinical subgroup tag (e.g., ViewPosition) from a DICOM header."""
    if path.suffix.lower() != ".dcm":
        return "unknown"
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        val = getattr(ds, subgroup_col, None)
        if val is None or str(val).strip() == "":
            return "unknown"
        return str(val).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _standardize_dataframe(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    image_dir: Path,
    default_split: str | None = None,
) -> pd.DataFrame:
    """Deduplicate multi-row annotations (e.g., bboxes) to image level and standardize columns."""
    cols = cfg["columns"]
    pid_col = cols["patient_id"]
    eid_col = cols.get("exam_id") or pid_col
    iid_col = cols.get("image_id") or pid_col
    path_col = cols.get("image_path")
    target_col = cols["target"]
    sub_col = cols.get("subgroup")
    ext = cols.get("image_ext", ".png")

    work = df.copy()
    if eid_col not in work.columns:
        work[eid_col] = work[pid_col]
    if iid_col not in work.columns:
        work[iid_col] = work[pid_col]

    # Collapse duplicate rows per image (e.g., multiple bboxes per image) without subsampling
    agg_dict: dict[str, Any] = {
        pid_col: "first",
        eid_col: "first",
        target_col: "max",
    }
    if path_col and path_col in work.columns:
        agg_dict[path_col] = "first"
    if sub_col and sub_col in work.columns:
        agg_dict[sub_col] = "first"

    grouped = work.groupby(iid_col, as_index=False, sort=False).agg(agg_dict)

    out = pd.DataFrame(
        {
            "patient_id": grouped[pid_col].astype(str),
            "exam_id": grouped[eid_col].astype(str),
            "image_id": grouped[iid_col].astype(str),
            "target": grouped[target_col].astype(int),
        }
    )
    out["image_path"] = [
        str(resolve_image_path(row, image_dir, path_col, iid_col, ext))
        for _, row in grouped.iterrows()
    ]
    if sub_col and sub_col in grouped.columns:
        out["subgroup"] = grouped[sub_col].fillna("unknown").astype(str)
    else:
        out["subgroup"] = "all"

    if default_split is not None:
        out["split"] = default_split
        out["fold"] = -1
    return out


def _assert_zero_patient_leakage(df: pd.DataFrame) -> None:
    """Verify strictly disjoint patient_id sets across train, val, and test partitions."""
    splits = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in df["split"].unique()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = splits[names[i]].intersection(splits[names[j]])
            if overlap:
                raise AssertionError(
                    f"Patient leakage detected between '{names[i]}' and '{names[j]}': "
                    f"{len(overlap)} overlapping patient_ids."
                )


def _compute_dataset_summary(df: pd.DataFrame, corrupted: list[dict[str, str]]) -> dict[str, Any]:
    """Compute exact patient, exam, image, and target counts per split."""
    summary: dict[str, Any] = {
        "total_valid_images": int(len(df)),
        "total_corrupted_excluded": int(len(corrupted)),
        "splits": {},
    }
    for split_name, sub in df.groupby("split", sort=False):
        summary["splits"][str(split_name)] = {
            "patients": int(sub["patient_id"].nunique()),
            "exams": int(sub["exam_id"].nunique()),
            "images": int(len(sub)),
            "target_counts": {str(k): int(v) for k, v in sub["target"].value_counts().sort_index().items()},
            "subgroups": {str(k): int(v) for k, v in sub["subgroup"].value_counts().items()},
        }
    return summary


def prepare_splits(cfg: dict[str, Any], force_recompute: bool = False) -> pd.DataFrame:
    """Load official dataset, audit corrupted files, build patient-level split, and save artifacts.

    Reuses cached `outputs/splits/patient_split.csv` if already created unless
    `force_recompute=True`. Never subsamples the dataset.
    """
    out_dir = Path(cfg["paths"]["output_dir"])
    splits_dir = ensure_dir(out_dir / "splits")
    logs_dir = ensure_dir(out_dir / "logs")
    split_csv = splits_dir / "patient_split.csv"
    corrupted_json = logs_dir / "corrupted_files.json"
    summary_json = logs_dir / "dataset_summary.json"

    if split_csv.exists() and not force_recompute:
        df = pd.read_csv(split_csv, dtype={"patient_id": str, "exam_id": str, "image_id": str, "subgroup": str})
        _assert_zero_patient_leakage(df)
        return df

    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    image_dir = Path(paths_cfg["image_dir"])
    train_raw = pd.read_csv(paths_cfg["train_csv"])
    if paths_cfg.get("metadata_csv"):
        meta_df = pd.read_csv(paths_cfg["metadata_csv"])
        join_key = cfg["columns"].get("image_id") or cfg["columns"]["patient_id"]
        if join_key in meta_df.columns and join_key in train_raw.columns:
            train_raw = train_raw.merge(meta_df, on=join_key, how="left")

    df_main = _standardize_dataframe(train_raw, cfg, image_dir=image_dir)

    frames = [df_main]
    has_official_val = bool(paths_cfg.get("val_csv"))
    has_official_test = bool(paths_cfg.get("test_csv"))

    if has_official_val:
        val_raw = pd.read_csv(paths_cfg["val_csv"])
        val_dir = Path(paths_cfg.get("val_image_dir") or image_dir)
        frames.append(_standardize_dataframe(val_raw, cfg, image_dir=val_dir, default_split="val"))
        df_main["split"] = "train"
        df_main["fold"] = -1

    if has_official_test:
        test_raw = pd.read_csv(paths_cfg["test_csv"])
        test_dir = Path(paths_cfg.get("test_image_dir") or image_dir)
        frames.append(_standardize_dataframe(test_raw, cfg, image_dir=test_dir, default_split="test"))

    if not has_official_val:
        n_splits = int(data_cfg.get("n_splits", 5))
        val_fold = int(data_cfg.get("val_fold", 0))
        test_fold = data_cfg.get("test_fold")
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        df_main["fold"] = -1
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(df_main, df_main["target"], df_main["patient_id"])):
            df_main.loc[df_main.index[val_idx], "fold"] = fold_idx

        df_main["split"] = "train"
        df_main.loc[df_main["fold"] == val_fold, "split"] = "val"
        if test_fold is not None and not has_official_test:
            df_main.loc[df_main["fold"] == int(test_fold), "split"] = "test"

    df_all = pd.concat(frames, ignore_index=True)

    # Audit unreadable/corrupted files without subsampling
    corrupted_records: list[dict[str, str]] = []
    if data_cfg.get("verify_images", True):
        valid_mask = np.ones(len(df_all), dtype=bool)
        sub_col = cfg["columns"].get("subgroup")
        need_dicom_subgroup = bool(sub_col and (df_all["subgroup"] == "all").all())
        for idx, row in tqdm(df_all.iterrows(), total=len(df_all), desc="Verifying dataset integrity"):
            p = Path(row["image_path"])
            ok, reason = _check_image_readable(p)
            if not ok:
                valid_mask[idx] = False
                corrupted_records.append(
                    {
                        "patient_id": str(row["patient_id"]),
                        "image_id": str(row["image_id"]),
                        "image_path": str(p),
                        "split": str(row["split"]),
                        "reason": str(reason),
                    }
                )
            elif need_dicom_subgroup and sub_col:
                df_all.at[idx, "subgroup"] = _extract_dicom_subgroup(p, sub_col)
        df_all = df_all.loc[valid_mask].reset_index(drop=True)

    _assert_zero_patient_leakage(df_all)

    with open(corrupted_json, "w", encoding="utf-8") as f:
        json.dump(
            {"corrupted_count": len(corrupted_records), "files": corrupted_records},
            f,
            indent=2,
        )

    df_all.to_csv(split_csv, index=False)
    summary = _compute_dataset_summary(df_all, corrupted_records)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved patient split (%d images) to %s", len(df_all), split_csv)
    return df_all


class MedicalImageDataset(Dataset):
    """PyTorch Dataset returning (3-channel normalized tensor, label, metadata dict)."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Callable[..., dict[str, Any]],
        task_type: str = "binary",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.task_type = task_type

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, str]]:
        row = self.df.iloc[idx]
        img = load_medical_image_rgb(row["image_path"])
        augmented = self.transform(image=img)
        tensor_img: torch.Tensor = augmented["image"]

        if self.task_type == "binary":
            label = torch.tensor(float(row["target"]), dtype=torch.float32)
        else:
            label = torch.tensor(int(row["target"]), dtype=torch.long)

        meta = {
            "patient_id": str(row["patient_id"]),
            "exam_id": str(row["exam_id"]),
            "image_id": str(row["image_id"]),
            "subgroup": str(row["subgroup"]),
            "image_path": str(row["image_path"]),
        }
        return tensor_img, label, meta
