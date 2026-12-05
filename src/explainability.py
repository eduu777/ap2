"""Explainability pipeline: Grad-CAM++ (CNN & ViT), Captum IG/Occlusion, Adebayo sanity test, and ROI metrics."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, Occlusion
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src import ensure_dir, load_config, set_seed
from src.augmentations import build_transforms
from src.dataset import load_medical_image_rgb, prepare_splits
from src.models import MedicalVisionModel, build_model


def _find_target_layer_and_reshape(model: MedicalVisionModel, image_size: int) -> tuple[nn.Module, Any]:
    """Select an appropriate target layer and ViT token reshape_transform for Grad-CAM++."""
    net = model.net
    family = model.family
    backend = model.backend

    def vit_reshape(tensor: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        if tensor.ndim == 4:
            # Swin-style (B, H, W, C) -> (B, C, H, W)
            if tensor.shape[1] == tensor.shape[2] and tensor.shape[3] > tensor.shape[1]:
                return tensor.permute(0, 3, 1, 2).contiguous()
            return tensor
        # Token sequence (B, N, C) possibly with CLS + register tokens
        bsz, n_tokens, dim = tensor.shape
        patch_size = 14 if ("dinov2" in model.model_id or "rad-dino" in model.model_id) else 16
        side = image_size // patch_size
        n_spatial = side * side
        if n_tokens < n_spatial:
            side = int(math.isqrt(max(1, n_tokens - 1)))
            n_spatial = side * side
        spatial = tensor[:, -n_spatial:, :]
        return spatial.reshape(bsz, side, side, dim).permute(0, 3, 1, 2).contiguous()

    if backend == "hf":
        # Last transformer block norm1 before final block output
        layer = net.encoder.encoder.layer[-1].norm1
        return layer, vit_reshape

    if backend == "txrv":
        return net.backbone.features.denseblock4, None

    if family in ("vit", "dinov2"):
        if hasattr(net, "blocks"):
            return net.blocks[-1].norm1, vit_reshape
        if hasattr(net, "layers"):  # Swin
            return net.layers[-1].blocks[-1].norm1, vit_reshape

    # CNNs in timm (ConvNeXt, EfficientNet, ResNet, DenseNet)
    if hasattr(net, "stages"):  # ConvNeXt
        return net.stages[-1].blocks[-1], None
    if hasattr(net, "conv_head"):  # EfficientNet
        return net.conv_head, None
    if hasattr(net, "layer4"):  # ResNet
        return net.layer4[-1], None

    # Generic fallback: last Conv2d layer
    last_conv = None
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError(f"Unable to determine Grad-CAM target layer for {model.model_name}.")
    return last_conv, None


def compute_gradcam_pp(
    model: MedicalVisionModel,
    input_tensor: torch.Tensor,
    target_class: int,
    image_size: int,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM++ heatmap (H, W) for a single sample."""
    model.eval()
    target_layer, reshape_tf = _find_target_layer_and_reshape(model, image_size=image_size)
    cam = GradCAMPlusPlus(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_tf,
    )
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0)
    if grayscale_cam.max() > grayscale_cam.min():
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min())
    return grayscale_cam.astype(np.float32)


def compute_integrated_gradients(
    model: MedicalVisionModel,
    input_tensor: torch.Tensor,
    target_class: int,
    n_steps: int = 24,
) -> np.ndarray:
    """Compute positive-magnitude [0, 1] Integrated Gradients attribution map (H, W) via Captum."""
    model.eval()
    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(input_tensor)
    attr = ig.attribute(input_tensor, baselines=baseline, target=target_class, n_steps=n_steps)
    sal = attr.squeeze(0).abs().sum(dim=0).detach().cpu().numpy()
    if sal.max() > sal.min():
        sal = (sal - sal.min()) / (sal.max() - sal.min())
    return sal.astype(np.float32)


def compute_occlusion_map(
    model: MedicalVisionModel,
    input_tensor: torch.Tensor,
    target_class: int,
    patch_size: int = 16,
    stride: int = 8,
) -> np.ndarray:
    """Compute perturbation-based [0, 1] Occlusion sensitivity map (H, W) via Captum."""
    model.eval()
    occ = Occlusion(model)
    attr = occ.attribute(
        input_tensor,
        strides=(3, stride, stride),
        sliding_window_shapes=(3, patch_size, patch_size),
        baselines=0.0,
        target=target_class,
    )
    sal = np.maximum(attr.squeeze(0).mean(dim=0).detach().cpu().numpy(), 0.0)
    if sal.max() > sal.min():
        sal = (sal - sal.min()) / (sal.max() - sal.min())
    return sal.astype(np.float32)


def select_unbiased_cases(pred_df: pd.DataFrame, n_per_bucket: int = 2, task_type: str = "binary") -> pd.DataFrame:
    """Deterministically select TP, FP, FN, TN (highest confidence) and near-threshold cases."""
    work = pred_df.copy().reset_index(drop=True)
    thr = float(work["threshold"].iloc[0]) if "threshold" in work.columns else 0.5
    selected_rows: list[pd.DataFrame] = []
    used_ids: set[str] = set()

    def _pick(sub: pd.DataFrame, bucket: str, sort_col: str, ascending: bool, k: int) -> None:
        sub = sub[~sub["image_id"].isin(used_ids)].sort_values(sort_col, ascending=ascending).head(k)
        if len(sub) > 0:
            sub = sub.copy()
            sub["bucket"] = bucket
            selected_rows.append(sub)
            used_ids.update(sub["image_id"].astype(str).tolist())

    if task_type == "binary":
        _pick(work[(work["y_true"] == 1) & (work["y_pred"] == 1)], "TP", "y_prob", False, n_per_bucket)
        _pick(work[(work["y_true"] == 0) & (work["y_pred"] == 1)], "FP", "y_prob", False, n_per_bucket)
        _pick(work[(work["y_true"] == 1) & (work["y_pred"] == 0)], "FN", "y_prob", True, n_per_bucket)
        _pick(work[(work["y_true"] == 0) & (work["y_pred"] == 0)], "TN", "y_prob", True, n_per_bucket)
        work["dist_thr"] = (work["y_prob"] - thr).abs()
        _pick(work, "Near-Threshold", "dist_thr", True, n_per_bucket)
    else:
        _pick(work[(work["y_true"] > 0) & (work["y_pred"] == work["y_true"])], "TP", "y_prob", False, n_per_bucket)
        _pick(work[(work["y_true"] == 0) & (work["y_pred"] != 0)], "FP", "y_prob", False, n_per_bucket)
        _pick(work[(work["y_true"] > 0) & (work["y_pred"] == 0)], "FN", "y_prob", False, n_per_bucket)
        _pick(work[(work["y_true"] == 0) & (work["y_pred"] == 0)], "TN", "y_prob", False, n_per_bucket)
        _pick(work, "Near-Threshold", "y_prob", True, n_per_bucket)

    return pd.concat(selected_rows, ignore_index=True) if selected_rows else work.head(0)


def _reset_module_weights(mod: nn.Module) -> None:
    """Re-initialize weights of a leaf module for Adebayo cascading randomization."""
    if hasattr(mod, "reset_parameters"):
        mod.reset_parameters()
    else:
        for p in mod.parameters(recurse=False):
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)


def run_adebayo_sanity_test(
    model: MedicalVisionModel,
    input_tensor: torch.Tensor,
    target_class: int,
    image_size: int,
    ig_steps: int = 24,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Cascading top-to-bottom weight randomization sanity check (Adebayo et al., NeurIPS 2018)."""
    set_seed(seed)
    orig_gcam = compute_gradcam_pp(model, input_tensor, target_class, image_size)
    orig_ig = compute_integrated_gradients(model, input_tensor, target_class, n_steps=ig_steps)

    fractions = [0.0, 0.25, 0.50, 0.75, 1.0]
    rows: list[dict[str, Any]] = []
    maps: dict[str, np.ndarray] = {"Original_GradCAM": orig_gcam, "Original_IG": orig_ig}

    for frac in fractions:
        if frac == 0.0:
            rows.append(
                {
                    "randomized_fraction": 0.0,
                    "gradcam_spearman_r": 1.0,
                    "ig_spearman_r": 1.0,
                }
            )
            continue

        perturbed = copy.deepcopy(model)
        leaf_mods = [m for m in perturbed.modules() if len(list(m.children())) == 0 and any(True for _ in m.parameters())]
        n_reset = max(1, int(round(frac * len(leaf_mods))))
        for mod in leaf_mods[-n_reset:]:
            _reset_module_weights(mod)

        p_gcam = compute_gradcam_pp(perturbed, input_tensor, target_class, image_size)
        p_ig = compute_integrated_gradients(perturbed, input_tensor, target_class, n_steps=ig_steps)

        r_gcam = float(st.spearmanr(orig_gcam.ravel(), p_gcam.ravel()).statistic)
        r_ig = float(st.spearmanr(orig_ig.ravel(), p_ig.ravel()).statistic)
        rows.append(
            {
                "randomized_fraction": frac,
                "gradcam_spearman_r": 0.0 if np.isnan(r_gcam) else r_gcam,
                "ig_spearman_r": 0.0 if np.isnan(r_ig) else r_ig,
            }
        )
        maps[f"Rand_{int(frac*100)}%_GradCAM"] = p_gcam
        maps[f"Rand_{int(frac*100)}%_IG"] = p_ig

    return pd.DataFrame(rows), maps


def compute_roi_metrics(
    saliency: np.ndarray,
    bboxes_xywh: list[tuple[float, float, float, float]],
    orig_h: int,
    orig_w: int,
) -> dict[str, float]:
    """Compute Pointing Game hit and Energy-in-ROI fraction when ground-truth bboxes exist."""
    h, w = saliency.shape
    mask = np.zeros((h, w), dtype=bool)
    sx, sy = w / max(1.0, float(orig_w)), h / max(1.0, float(orig_h))
    for x, y, bw, bh in bboxes_xywh:
        x1 = max(0, int(round(x * sx)))
        y1 = max(0, int(round(y * sy)))
        x2 = min(w, int(round((x + bw) * sx)))
        y2 = min(h, int(round((y + bh) * sy)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True

    if not mask.any():
        return {"pointing_game": float("nan"), "energy_in_roi": float("nan")}

    max_y, max_x = np.unravel_index(np.argmax(saliency), saliency.shape)
    pointing_hit = float(mask[max_y, max_x])
    total_energy = float(np.maximum(saliency, 0.0).sum())
    roi_energy = float(np.maximum(saliency[mask], 0.0).sum())
    energy_frac = roi_energy / total_energy if total_energy > 1e-12 else 0.0
    return {"pointing_game": pointing_hit, "energy_in_roi": energy_frac}


def _load_checkpoint_model(run_id: str, cfg: dict[str, Any], device: torch.device) -> tuple[MedicalVisionModel, str]:
    """Load trained weights from checkpoint directory for a given run_id."""
    ckpt_path = Path(cfg["paths"]["output_dir"]) / "checkpoints" / run_id / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    model = build_model(model_name=model_name, cfg=cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_name


def _pick_representative_models(cfg: dict[str, Any]) -> dict[str, str]:
    """Identify best CNN, best ViT/DINOv2/Medical, and frozen baseline run_ids from summary CSV."""
    out_root = Path(cfg["paths"]["output_dir"])
    summary_csv = out_root / "tables" / "all_experiments_summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError("Run evaluate_stats.py before explainability.py so summary CSV exists.")
    summary_df = pd.read_csv(summary_csv)
    metric_col = f"{cfg['experiment']['primary_metric']}_mean"
    seed0 = int(cfg["experiment"]["seeds"][0])

    def _to_run_id(row: pd.Series) -> str:
        return f"{row['exp']}_{row['model']}_{row['mode']}_{row['strategy']}_{row['aug']}_seed{seed0}"

    cnn_models = [k for k, v in cfg["models"].items() if v["family"] == "cnn"]
    vit_models = [k for k, v in cfg["models"].items() if v["family"] in ("vit", "dinov2", "medical")]

    reps: dict[str, str] = {}
    cnn_sub = summary_df[(summary_df["model"].isin(cnn_models)) & (summary_df["mode"] == "finetune")]
    if len(cnn_sub) > 0:
        reps["Best CNN (FT)"] = _to_run_id(cnn_sub.sort_values(metric_col, ascending=False).iloc[0])

    vit_sub = summary_df[(summary_df["model"].isin(vit_models)) & (summary_df["mode"] == "finetune")]
    if len(vit_sub) > 0:
        reps["Best ViT/Med (FT)"] = _to_run_id(vit_sub.sort_values(metric_col, ascending=False).iloc[0])

    frz_sub = summary_df[summary_df["mode"] == "frozen"]
    if len(frz_sub) > 0:
        reps["Frozen Probe"] = _to_run_id(frz_sub.sort_values(metric_col, ascending=False).iloc[0])

    if not reps:
        reps["Best Overall"] = _to_run_id(summary_df.sort_values(metric_col, ascending=False).iloc[0])
    return reps


def run_explainability_pipeline(cfg: dict[str, Any]) -> dict[str, Path]:
    """Generate unbiased case selection, multi-architecture CAM/IG panel, Adebayo test, and ROI scores."""
    out_root = Path(cfg["paths"]["output_dir"])
    exp_dir = ensure_dir(out_root / "explainability")
    fig_dir = ensure_dir(out_root / "figures")
    tables_dir = ensure_dir(out_root / "tables")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = int(cfg["data"]["image_size"])
    task_type = str(cfg["experiment"]["task_type"])
    xai_cfg = cfg["explainability"]

    reps = _pick_representative_models(cfg)
    primary_run_id = list(reps.values())[0]
    pred_path = out_root / "predictions" / f"{primary_run_id}.parquet"
    pred_df = pd.read_parquet(pred_path)

    selected_df = select_unbiased_cases(pred_df, n_per_bucket=int(xai_cfg["n_per_bucket"]), task_type=task_type)
    splits_df = prepare_splits(cfg)[["image_id", "image_path"]].drop_duplicates("image_id")
    selected_df = selected_df.merge(splits_df, on="image_id", how="left")
    selected_csv = exp_dir / "selected_cases.csv"
    selected_df.to_csv(selected_csv, index=False)

    # Load optional bounding boxes for Pointing Game / Energy-in-ROI
    bbox_lookup: dict[str, list[tuple[float, float, float, float]]] = {}
    bbox_csv = cfg["paths"].get("bbox_csv")
    bbox_cols = cfg["columns"].get("bbox_cols", [])
    if bbox_csv and Path(bbox_csv).exists() and len(bbox_cols) == 4:
        bdf = pd.read_csv(bbox_csv)
        iid_col = cfg["columns"].get("image_id") or cfg["columns"]["patient_id"]
        if all(c in bdf.columns for c in [iid_col, *bbox_cols]):
            for _, r in bdf.dropna(subset=bbox_cols).iterrows():
                bbox_lookup.setdefault(str(r[iid_col]), []).append(
                    tuple(float(r[c]) for c in bbox_cols)  # type: ignore[misc]
                )

    loaded_models: dict[str, tuple[MedicalVisionModel, str]] = {
        label: _load_checkpoint_model(rid, cfg, device) for label, rid in reps.items()
    }

    # Build architectural comparison panel on selected cases (show up to 5 representative cases: 1 per bucket)
    panel_cases = selected_df.groupby("bucket", sort=False).first().reset_index()
    n_rows = len(panel_cases)
    n_cols = 1 + 2 * len(loaded_models)  # Original + (Grad-CAM++, IG) per model
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.7 * n_rows), dpi=300)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    roi_rows: list[dict[str, Any]] = []
    for r_idx, case in panel_cases.iterrows():
        raw_img = load_medical_image_rgb(case["image_path"])
        orig_h, orig_w = raw_img.shape[:2]
        rgb_resized = cv2.resize(raw_img, (image_size, image_size)).astype(np.float32) / 255.0

        axes[r_idx, 0].imshow(rgb_resized)
        axes[r_idx, 0].set_title(
            f"{case['bucket']}\ny={case['y_true']}, p={case['y_prob']:.2f}", fontsize=8
        )
        axes[r_idx, 0].axis("off")

        c_idx = 1
        for label, (mdl, mdl_name) in loaded_models.items():
            m_cfg = cfg["models"][mdl_name]
            tf = build_transforms("none", image_size, m_cfg["mean"], m_cfg["std"], is_train=False)
            inp = tf(image=raw_img)["image"].unsqueeze(0).to(device)
            tgt = 0 if task_type == "binary" else int(case["y_pred"])

            gcam = compute_gradcam_pp(mdl, inp, tgt, image_size=image_size)
            ig_map = compute_integrated_gradients(mdl, inp, tgt, n_steps=int(xai_cfg["ig_steps"]))

            gcam_overlay = show_cam_on_image(rgb_resized, gcam, use_rgb=True)
            axes[r_idx, c_idx].imshow(gcam_overlay)
            axes[r_idx, c_idx].set_title(f"{label}\nGrad-CAM++", fontsize=8)
            axes[r_idx, c_idx].axis("off")

            axes[r_idx, c_idx + 1].imshow(rgb_resized)
            axes[r_idx, c_idx + 1].imshow(ig_map, cmap="inferno", alpha=0.55)
            axes[r_idx, c_idx + 1].set_title(f"{label}\nInt. Grad.", fontsize=8)
            axes[r_idx, c_idx + 1].axis("off")
            c_idx += 2

            if str(case["image_id"]) in bbox_lookup:
                boxes = bbox_lookup[str(case["image_id"])]
                m_cam = compute_roi_metrics(gcam, boxes, orig_h, orig_w)
                m_ig = compute_roi_metrics(ig_map, boxes, orig_h, orig_w)
                roi_rows.append({"model": label, "method": "Grad-CAM++", "image_id": case["image_id"], **m_cam})
                roi_rows.append({"model": label, "method": "IntegratedGradients", "image_id": case["image_id"], **m_ig})

    plt.tight_layout()
    panel_path = fig_dir / "explainability_panel.png"
    fig.savefig(panel_path, dpi=300, bbox_inches="tight")
    fig.savefig(panel_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Adebayo Weight Randomization Sanity Check on top TP case with best model
    tp_cases = selected_df[selected_df["bucket"] == "TP"]
    sanity_case = tp_cases.iloc[0] if len(tp_cases) > 0 else selected_df.iloc[0]
    best_label = list(loaded_models.keys())[0]
    best_mdl, best_mdl_name = loaded_models[best_label]
    m_cfg = cfg["models"][best_mdl_name]
    tf = build_transforms("none", image_size, m_cfg["mean"], m_cfg["std"], is_train=False)
    sanity_raw = load_medical_image_rgb(sanity_case["image_path"])
    sanity_rgb = cv2.resize(sanity_raw, (image_size, image_size)).astype(np.float32) / 255.0
    sanity_inp = tf(image=sanity_raw)["image"].unsqueeze(0).to(device)
    sanity_tgt = 0 if task_type == "binary" else int(sanity_case["y_pred"])

    adebayo_df, adebayo_maps = run_adebayo_sanity_test(
        best_mdl,
        sanity_inp,
        sanity_tgt,
        image_size=image_size,
        ig_steps=int(xai_cfg["ig_steps"]),
        seed=int(xai_cfg.get("sanity_seed", 42)),
    )
    adebayo_csv = tables_dir / "adebayo_sanity.csv"
    adebayo_df.to_csv(adebayo_csv, index=False)

    # Plot Adebayo Sanity Figure (Grad-CAM++ & IG across randomization levels)
    levels = ["Original", "Rand_25%", "Rand_50%", "Rand_75%", "Rand_100%"]
    sfig, saxes = plt.subplots(2, len(levels), figsize=(2.6 * len(levels), 5.2), dpi=300)
    for j, lv in enumerate(levels):
        cam_map = adebayo_maps[f"{lv}_GradCAM"]
        ig_m = adebayo_maps[f"{lv}_IG"]
        r_cam = adebayo_df.iloc[j]["gradcam_spearman_r"]
        r_ig = adebayo_df.iloc[j]["ig_spearman_r"]

        saxes[0, j].imshow(show_cam_on_image(sanity_rgb, cam_map, use_rgb=True))
        saxes[0, j].set_title(f"Grad-CAM++ ({lv})\nSpearman r={r_cam:.2f}", fontsize=8)
        saxes[0, j].axis("off")

        saxes[1, j].imshow(sanity_rgb)
        saxes[1, j].imshow(ig_m, cmap="inferno", alpha=0.55)
        saxes[1, j].set_title(f"Int. Grad. ({lv})\nSpearman r={r_ig:.2f}", fontsize=8)
        saxes[1, j].axis("off")

    plt.tight_layout()
    adebayo_fig = fig_dir / "adebayo_sanity.png"
    sfig.savefig(adebayo_fig, dpi=300, bbox_inches="tight")
    sfig.savefig(adebayo_fig.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(sfig)

    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(tables_dir / "roi_localization.csv", index=False)

    print(f"Explainability artifacts saved to {fig_dir} and {exp_dir}.")
    return {"panel": panel_path, "adebayo_fig": adebayo_fig, "selected": selected_csv}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explainability and Adebayo sanity check.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_explainability_pipeline(cfg)


if __name__ == "__main__":
    main()
