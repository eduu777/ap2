"""Modular training loop with FP16 AMP, AdamW, early stopping, and OOF/test prediction export."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import ensure_dir, get_gpu_info, load_config, set_seed
from src.augmentations import VALID_POLICIES, build_transforms
from src.dataset import MedicalImageDataset, prepare_splits
from src.finetune_strategies import VALID_MODES, VALID_STRATEGIES, create_finetune_controller
from src.models import build_model


def build_run_id(exp: str, model: str, mode: str, strategy: str, aug: str, seed: int) -> str:
    """Canonical experiment identifier used across checkpoints, logs, and prediction parquets."""
    return f"{exp}_{model}_{mode}_{strategy}_{aug}_seed{seed}"


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, criterion: str = "youden") -> float:
    """Select optimal binary decision threshold strictly on validation predictions."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.round(np.linspace(0.05, 0.95, 181), 4))
    best_thr = 0.5
    best_score = -np.inf
    for thr in candidates:
        preds = (y_prob >= thr).astype(int)
        if criterion == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        else:
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            score = sens + spec - 1.0  # Youden's J
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    task_type: str = "binary",
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute primary and secondary clinical classification metrics."""
    if task_type == "binary":
        y_pred = (y_prob >= threshold).astype(int)
        has_both = len(np.unique(y_true)) > 1
        roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
        pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = float(tp / max(1, tp + fn))
        spec = float(tn / max(1, tn + fp))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1": f1,
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "sensitivity": sens,
            "specificity": spec,
            "accuracy": float((y_pred == y_true).mean()),
        }

    # Multiclass / Ordinal
    y_pred = np.argmax(y_prob, axis=1)
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = float("nan")
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    return {
        "roc_auc": roc_auc,
        "pr_auc": float("nan"),
        "f1": f1_macro,
        "f1_macro": f1_macro,
        "qwk": qwk,
        "sensitivity": float("nan"),
        "specificity": float("nan"),
        "accuracy": float((y_pred == y_true).mean()),
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task_type: str,
    use_amp: bool,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and collect sample metadata, labels, and probabilities."""
    model.eval()
    rows: list[dict[str, str]] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets, meta in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(images)

        if task_type == "binary":
            probs = torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy()
        else:
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        all_probs.append(probs)
        all_targets.append(targets.numpy())
        batch_len = len(meta["image_id"])
        for i in range(batch_len):
            rows.append(
                {
                    "patient_id": meta["patient_id"][i],
                    "exam_id": meta["exam_id"][i],
                    "image_id": meta["image_id"][i],
                    "subgroup": meta["subgroup"][i],
                }
            )

    meta_df = pd.DataFrame(rows)
    y_true = np.concatenate(all_targets, axis=0).astype(int)
    y_prob = np.concatenate(all_probs, axis=0)
    return meta_df, y_true, y_prob


def _build_prediction_frame(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    task_type: str,
    threshold: float,
    split_name: str,
    run_meta: dict[str, Any],
) -> pd.DataFrame:
    """Format predictions dataframe matching required parquet schema."""
    out = meta_df.copy()
    out["y_true"] = y_true
    if task_type == "binary":
        out["y_prob"] = y_prob.astype(np.float64)
        out["y_pred"] = (y_prob >= threshold).astype(int)
    else:
        out["y_pred"] = np.argmax(y_prob, axis=1).astype(int)
        out["y_prob"] = np.max(y_prob, axis=1).astype(np.float64)
        for c in range(y_prob.shape[1]):
            out[f"y_prob_c{c}"] = y_prob[:, c].astype(np.float64)

    out["threshold"] = float(threshold)
    out["split"] = split_name
    for k in ("exp", "model", "mode", "strategy", "aug", "seed"):
        out[k] = run_meta[k]
    return out


def train_and_evaluate(
    cfg: dict[str, Any],
    exp: str,
    model_name: str,
    mode: str,
    strategy: str,
    aug: str,
    seed: int,
    skip_if_exists: bool = False,
) -> dict[str, Any]:
    """Execute one full training + validation + test run for a specific configuration and seed."""
    run_id = build_run_id(exp, model_name, mode, strategy, aug, seed)
    out_root = Path(cfg["paths"]["output_dir"])
    ckpt_dir = ensure_dir(out_root / "checkpoints" / run_id)
    pred_dir = ensure_dir(out_root / "predictions")
    run_log_dir = ensure_dir(out_root / "logs" / "runs")
    log_path = run_log_dir / f"{run_id}.json"
    pred_path = pred_dir / f"{run_id}.parquet"
    best_ckpt_path = ckpt_dir / "best_model.pt"

    if skip_if_exists and log_path.exists() and pred_path.exists() and best_ckpt_path.exists():
        print(f"[SKIP] {run_id} already completed.")
        with open(log_path, "r", encoding="utf-8") as f:
            return json.load(f)

    set_seed(seed, deterministic=True)
    gpu_info = get_gpu_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["models"][model_name]

    task_type = str(exp_cfg["task_type"])
    primary_metric = str(exp_cfg["primary_metric"])
    thr_criterion = str(exp_cfg.get("threshold_criterion", "youden"))
    image_size = int(data_cfg["image_size"])
    allow_flip = bool(exp_cfg.get("allow_horizontal_flip", False))
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and device.type == "cuda"
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    df_splits = prepare_splits(cfg)
    train_df = df_splits[df_splits["split"] == "train"].reset_index(drop=True)
    val_df = df_splits[df_splits["split"] == "val"].reset_index(drop=True)
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)

    train_tf = build_transforms(
        policy=aug,
        image_size=image_size,
        mean=model_cfg["mean"],
        std=model_cfg["std"],
        allow_horizontal_flip=allow_flip,
        is_train=True,
    )
    eval_tf = build_transforms(
        policy="none",
        image_size=image_size,
        mean=model_cfg["mean"],
        std=model_cfg["std"],
        allow_horizontal_flip=False,
        is_train=False,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_ds = MedicalImageDataset(train_df, transform=train_tf, task_type=task_type)
    val_ds = MedicalImageDataset(val_df, transform=eval_tf, task_type=task_type)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=gen,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader: DataLoader | None = None
    if len(test_df) > 0:
        test_ds = MedicalImageDataset(test_df, transform=eval_tf, task_type=task_type)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    model = build_model(model_name=model_name, cfg=cfg, pretrained=True).to(device)
    controller = create_finetune_controller(
        model=model,
        model_name=model_name,
        mode=mode,
        strategy=strategy,
        cfg=cfg,
        steps_per_epoch=max(1, len(train_loader)),
    )
    param_stats = model.count_parameters()

    if task_type == "binary":
        pos_weight = None
        if train_cfg.get("pos_weight_auto", False):
            n_pos = max(1, int((train_df["target"] == 1).sum()))
            n_neg = max(1, int((train_df["target"] == 0).sum()))
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epochs = int(train_cfg["epochs"])
    patience = int(train_cfg.get("early_stopping_patience", 5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    best_score = -np.inf
    best_epoch = -1
    no_improve = 0
    epoch_times: list[float] = []
    history: list[dict[str, float]] = []

    print(
        f"\n=== Running {run_id} | GPU={gpu_info['gpu_name']} | "
        f"Params: total={param_stats['total_params']:,}, trainable={param_stats['trainable_params']:,} ==="
    )

    for epoch in range(epochs):
        t0 = time.perf_counter()
        rebuilt = controller.on_epoch_start(epoch, model)
        if rebuilt:
            param_stats = model.count_parameters()
            print(f"  [Epoch {epoch+1}] Gradual unfreeze active -> trainable={param_stats['trainable_params']:,}")

        model.train()
        running_loss = 0.0
        n_samples = 0

        for images, targets, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            controller.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                if task_type == "binary":
                    loss = criterion(logits.squeeze(-1), targets)
                else:
                    loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(controller.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(controller.optimizer)
            scaler.update()
            controller.step_batch()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        train_loss = running_loss / max(1, n_samples)
        _, val_true, val_prob = predict_loader(model, val_loader, device, task_type, use_amp)
        val_metrics = compute_classification_metrics(val_true, val_prob, task_type=task_type, threshold=0.5)
        score = val_metrics.get(primary_metric, float("nan"))
        if np.isnan(score):
            score = -train_loss

        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "epoch_sec": dt, **val_metrics})
        print(
            f"  Epoch {epoch+1:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_{primary_metric}={score:.4f} | time={dt:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "val_score": best_score,
                    "run_id": run_id,
                    "model_name": model_name,
                    "mode": mode,
                    "strategy": strategy,
                    "aug": aug,
                    "seed": seed,
                },
                best_ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping triggered at epoch {epoch+1} (best epoch={best_epoch}).")
                break

    # Load best checkpoint strictly selected on validation
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_meta, val_true, val_prob = predict_loader(model, val_loader, device, task_type, use_amp)
    best_thr = (
        find_optimal_threshold(val_true, val_prob, criterion=thr_criterion) if task_type == "binary" else 0.5
    )
    final_val_metrics = compute_classification_metrics(val_true, val_prob, task_type=task_type, threshold=best_thr)

    run_meta = {
        "exp": exp,
        "model": model_name,
        "mode": mode,
        "strategy": strategy,
        "aug": aug,
        "seed": seed,
    }
    val_pred_df = _build_prediction_frame(
        val_meta, val_true, val_prob, task_type, best_thr, split_name="val", run_meta=run_meta
    )

    if test_loader is not None:
        test_meta, test_true, test_prob = predict_loader(model, test_loader, device, task_type, use_amp)
        final_test_metrics = compute_classification_metrics(
            test_true, test_prob, task_type=task_type, threshold=best_thr
        )
        eval_pred_df = _build_prediction_frame(
            test_meta, test_true, test_prob, task_type, best_thr, split_name="test", run_meta=run_meta
        )
        val_pred_df.to_parquet(pred_dir / f"{run_id}_val.parquet", index=False)
        eval_pred_df.to_parquet(pred_path, index=False)
        eval_split_name = "test"
    else:
        final_test_metrics = final_val_metrics
        val_pred_df.to_parquet(pred_path, index=False)
        eval_split_name = "val"

    # Update checkpoint with optimal validation threshold
    ckpt["threshold"] = best_thr
    torch.save(ckpt, best_ckpt_path)

    final_param_stats = model.count_parameters()
    run_summary = {
        "run_id": run_id,
        **run_meta,
        "eval_split": eval_split_name,
        "gpu": gpu_info,
        "total_params": final_param_stats["total_params"],
        "max_trainable_params": final_param_stats["trainable_params"],
        "best_epoch": best_epoch,
        "epochs_ran": len(epoch_times),
        "avg_epoch_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "total_train_sec": float(np.sum(epoch_times)),
        "optimal_val_threshold": best_thr,
        "val_metrics": final_val_metrics,
        "eval_metrics": final_test_metrics,
        "history": history,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print(
        f"[DONE] {run_id} | best_ep={best_epoch} | thr={best_thr:.3f} | "
        f"{eval_split_name}_{primary_metric}={final_test_metrics.get(primary_metric, float('nan')):.4f}"
    )
    return run_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a TP2 medical vision experiment.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--exp", type=str, required=True, help="Experiment block: A, B, or C")
    parser.add_argument("--model", type=str, required=True, help="Model key from config registry")
    parser.add_argument("--mode", type=str, required=True, choices=VALID_MODES)
    parser.add_argument("--strategy", type=str, default="cosine_warmup", choices=VALID_STRATEGIES)
    parser.add_argument("--aug", type=str, default="principal", choices=VALID_POLICIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_and_evaluate(
        cfg=cfg,
        exp=args.exp,
        model_name=args.model,
        mode=args.mode,
        strategy=args.strategy,
        aug=args.aug,
        seed=args.seed,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
