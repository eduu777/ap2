"""Statistical evaluation: 3-seed Mean +/- SD, patient-level bootstrap CI, DeLong test, subgroup analysis, and LaTeX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.metrics import roc_curve

from src import ensure_dir, load_config
from src.train import compute_classification_metrics


# ---------------------------------------------------------------------------
# Fast DeLong Test (Sun & Xu, 2014) for correlated ROC-AUC comparison
# ---------------------------------------------------------------------------

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute DeLong AUC vector and covariance matrix for m positive and n negative samples."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)

    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray) -> tuple[float, float, float]:
    """Exact paired two-sided DeLong test comparing ROC-AUC(probs_a) vs ROC-AUC(probs_b).

    Returns (auc_a, auc_b, p_value).
    """
    y_true = np.asarray(y_true, dtype=int)
    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    pos_count = int(y_sorted.sum())
    if pos_count == 0 or pos_count == len(y_true):
        return float("nan"), float("nan"), float("nan")

    preds = np.vstack([np.asarray(probs_a)[order], np.asarray(probs_b)[order]])
    aucs, cov = _fast_delong(preds, pos_count)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = diff / np.sqrt(var)
    p_val = float(2.0 * st.norm.sf(abs(z)))
    return float(aucs[0]), float(aucs[1]), p_val


# ---------------------------------------------------------------------------
# Patient-Level Stratified Bootstrap (B = 1000)
# ---------------------------------------------------------------------------

def _patient_strata(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Pre-index row positions per patient_id and stratify patients by max(y_true)."""
    patient_indices: dict[str, np.ndarray] = {}
    patient_labels: dict[str, int] = {}
    for pid, grp in df.groupby("patient_id", sort=False):
        patient_indices[str(pid)] = grp.index.to_numpy()
        patient_labels[str(pid)] = int(grp["y_true"].max())

    pos_patients = np.array([p for p, lbl in patient_labels.items() if lbl > 0])
    neg_patients = np.array([p for p, lbl in patient_labels.items() if lbl == 0])
    return pos_patients, neg_patients, patient_indices


def patient_stratified_bootstrap_ci(
    df: pd.DataFrame,
    metric_name: str,
    task_type: str = "binary",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% CI via patient-level stratified bootstrap."""
    work = df.reset_index(drop=True)
    y_true = work["y_true"].to_numpy()
    y_prob = _extract_prob_array(work, task_type)
    thr = float(work["threshold"].iloc[0]) if "threshold" in work.columns else 0.5
    point = compute_classification_metrics(y_true, y_prob, task_type=task_type, threshold=thr).get(
        metric_name, float("nan")
    )

    pos_pts, neg_pts, pt_idx = _patient_strata(work)
    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []

    for _ in range(n_bootstrap):
        sampled_pts = []
        if len(pos_pts) > 0:
            sampled_pts.append(rng.choice(pos_pts, size=len(pos_pts), replace=True))
        if len(neg_pts) > 0:
            sampled_pts.append(rng.choice(neg_pts, size=len(neg_pts), replace=True))
        all_pts = np.concatenate(sampled_pts)
        idx = np.concatenate([pt_idx[p] for p in all_pts])
        val = compute_classification_metrics(
            y_true[idx], y_prob[idx], task_type=task_type, threshold=thr
        ).get(metric_name, float("nan"))
        if not np.isnan(val):
            boot_vals.append(val)

    if not boot_vals:
        return float(point), float("nan"), float("nan")
    alpha = 1.0 - confidence
    lo = float(np.percentile(boot_vals, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return float(point), lo, hi


def paired_patient_bootstrap_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric_name: str,
    task_type: str = "binary",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired two-sided patient-level bootstrap test comparing Model A vs Model B."""
    merged = df_a[["patient_id", "image_id", "y_true", "threshold"]].merge(
        df_b[["image_id", "y_prob", "threshold"]],
        on="image_id",
        suffixes=("_a", "_b"),
    )
    prob_cols_a = [c for c in df_a.columns if c.startswith("y_prob_c")]
    if task_type == "binary":
        merged["prob_a"] = df_a.set_index("image_id").loc[merged["image_id"], "y_prob"].to_numpy()
        merged["prob_b"] = df_b.set_index("image_id").loc[merged["image_id"], "y_prob"].to_numpy()
    else:
        prob_a = df_a.set_index("image_id").loc[merged["image_id"], prob_cols_a].to_numpy()
        prob_b = df_b.set_index("image_id").loc[merged["image_id"], prob_cols_a].to_numpy()

    merged = merged.reset_index(drop=True)
    y_true = merged["y_true"].to_numpy()
    thr_a = float(merged["threshold_a"].iloc[0])
    thr_b = float(merged["threshold_b"].iloc[0])

    if task_type == "binary":
        pa = merged["prob_a"].to_numpy()
        pb = merged["prob_b"].to_numpy()
    else:
        pa = prob_a
        pb = prob_b

    score_a = compute_classification_metrics(y_true, pa, task_type=task_type, threshold=thr_a)[metric_name]
    score_b = compute_classification_metrics(y_true, pb, task_type=task_type, threshold=thr_b)[metric_name]

    pos_pts, neg_pts, pt_idx = _patient_strata(merged)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        sampled = []
        if len(pos_pts) > 0:
            sampled.append(rng.choice(pos_pts, size=len(pos_pts), replace=True))
        if len(neg_pts) > 0:
            sampled.append(rng.choice(neg_pts, size=len(neg_pts), replace=True))
        idx = np.concatenate([pt_idx[p] for p in np.concatenate(sampled)])
        sa = compute_classification_metrics(y_true[idx], pa[idx], task_type=task_type, threshold=thr_a)[metric_name]
        sb = compute_classification_metrics(y_true[idx], pb[idx], task_type=task_type, threshold=thr_b)[metric_name]
        if not (np.isnan(sa) or np.isnan(sb)):
            diffs.append(sa - sb)

    if not diffs:
        return float(score_a), float(score_b), float("nan")
    diffs_arr = np.asarray(diffs)
    p_val = float(2.0 * min(np.mean(diffs_arr <= 0.0), np.mean(diffs_arr >= 0.0)))
    p_val = min(1.0, max(p_val, 1.0 / (n_bootstrap + 1)))
    return float(score_a), float(score_b), p_val


def baseline_bootstrap_test(
    df: pd.DataFrame,
    baseline_value: float,
    metric_name: str,
    task_type: str = "binary",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> float:
    """One-sample patient-level bootstrap p-value against a scalar TP1 baseline metric."""
    work = df.reset_index(drop=True)
    y_true = work["y_true"].to_numpy()
    y_prob = _extract_prob_array(work, task_type)
    thr = float(work["threshold"].iloc[0]) if "threshold" in work.columns else 0.5
    pos_pts, neg_pts, pt_idx = _patient_strata(work)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_bootstrap):
        sampled = []
        if len(pos_pts) > 0:
            sampled.append(rng.choice(pos_pts, size=len(pos_pts), replace=True))
        if len(neg_pts) > 0:
            sampled.append(rng.choice(neg_pts, size=len(neg_pts), replace=True))
        idx = np.concatenate([pt_idx[p] for p in np.concatenate(sampled)])
        v = compute_classification_metrics(y_true[idx], y_prob[idx], task_type=task_type, threshold=thr).get(
            metric_name, float("nan")
        )
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan")
    arr = np.asarray(vals)
    p_val = float(2.0 * min(np.mean(arr <= baseline_value), np.mean(arr >= baseline_value)))
    return min(1.0, max(p_val, 1.0 / (n_bootstrap + 1)))


# ---------------------------------------------------------------------------
# Aggregation, Tables, and Figures
# ---------------------------------------------------------------------------

def _extract_prob_array(df: pd.DataFrame, task_type: str) -> np.ndarray:
    if task_type == "binary":
        return df["y_prob"].to_numpy(dtype=np.float64)
    prob_cols = sorted([c for c in df.columns if c.startswith("y_prob_c")], key=lambda s: int(s.split("_c")[1]))
    return df[prob_cols].to_numpy(dtype=np.float64)


def _load_all_runs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Load canonical prediction parquets and run metadata JSONs."""
    out_root = Path(cfg["paths"]["output_dir"])
    pred_dir = out_root / "predictions"
    run_log_dir = out_root / "logs" / "runs"

    frames: list[pd.DataFrame] = []
    for p in sorted(pred_dir.glob("*.parquet")):
        if p.stem.endswith("_val"):
            continue
        frames.append(pd.read_parquet(p))

    if not frames:
        raise FileNotFoundError(f"No prediction parquet files found in {pred_dir}.")

    all_preds = pd.concat(frames, ignore_index=True)
    run_logs: dict[str, dict[str, Any]] = {}
    for lp in sorted(run_log_dir.glob("*.json")):
        with open(lp, "r", encoding="utf-8") as f:
            data = json.load(f)
        run_logs[data["run_id"]] = data
    return all_preds, run_logs


def _average_seed_predictions(group_df: pd.DataFrame, task_type: str) -> pd.DataFrame:
    """Average predicted probabilities across seeds per image_id for patient-level CI/tests."""
    base_cols = ["patient_id", "exam_id", "image_id", "y_true", "subgroup"]
    if task_type == "binary":
        agg = (
            group_df.groupby("image_id", as_index=False, sort=False)
            .agg(
                patient_id=("patient_id", "first"),
                exam_id=("exam_id", "first"),
                y_true=("y_true", "first"),
                subgroup=("subgroup", "first"),
                y_prob=("y_prob", "mean"),
                threshold=("threshold", "mean"),
            )
        )
        return agg

    prob_cols = sorted([c for c in group_df.columns if c.startswith("y_prob_c")], key=lambda s: int(s.split("_c")[1]))
    agg_dict: dict[str, Any] = {c: "first" for c in base_cols if c != "image_id"}
    agg_dict["threshold"] = "mean"
    for c in prob_cols:
        agg_dict[c] = "mean"
    agg = group_df.groupby("image_id", as_index=False, sort=False).agg(agg_dict)
    probs = agg[prob_cols].to_numpy()
    agg["y_prob"] = np.max(probs, axis=1)
    return agg


def _format_pm(mean_v: float, std_v: float) -> str:
    if np.isnan(mean_v):
        return "--"
    return f"{mean_v:.3f} ± {std_v:.3f}"


def _format_ci(lo: float, hi: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "--"
    return f"[{lo:.3f}, {hi:.3f}]"


def _write_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """Export an IEEEtran-compatible booktabs LaTeX table."""
    latex_str = df.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        column_format="l" + "c" * (len(df.columns) - 1),
    )
    latex_str = latex_str.replace("\\begin{table}", "\\begin{table}[t]\n\\centering\n\\scriptsize")
    path.write_text(latex_str, encoding="utf-8")


def _plot_roc_comparison(
    seed_avg_map: dict[tuple[str, str, str, str, str], pd.DataFrame],
    cfg: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Plot ROC curves for Block A configurations on the same axes."""
    if cfg["experiment"]["task_type"] != "binary":
        return
    plt.figure(figsize=(6.2, 5.2), dpi=300)
    for key, df_avg in sorted(seed_avg_map.items()):
        exp, model, mode, strategy, aug = key
        if exp != "A":
            continue
        fpr, tpr, _ = roc_curve(df_avg["y_true"], df_avg["y_prob"])
        auc_v = compute_classification_metrics(
            df_avg["y_true"].to_numpy(), df_avg["y_prob"].to_numpy(), task_type="binary"
        )["roc_auc"]
        plt.plot(fpr, tpr, lw=1.8, label=f"{model} ({mode}) AUC={auc_v:.3f}")

    tp1 = cfg["tp1_baselines"]["classic"]
    plt.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label=f"Chance (AUC=0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title(f"ROC Curves — Block A ({cfg['experiment']['challenge_name']})")
    plt.legend(loc="lower right", fontsize=8, frameon=True)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curves_blockA.png", dpi=300)
    plt.savefig(fig_dir / "roc_curves_blockA.pdf", dpi=300)
    plt.close()


def _plot_ablation_bars(summary_df: pd.DataFrame, primary_metric: str, fig_dir: Path) -> None:
    """Bar chart with +/- SD error bars across Blocks A, B, C."""
    mean_col = f"{primary_metric}_mean"
    std_col = f"{primary_metric}_std"
    if mean_col not in summary_df.columns:
        return
    plot_df = summary_df.copy()
    plot_df["label"] = (
        plot_df["exp"]
        + ":"
        + plot_df["model"]
        + "/"
        + plot_df["mode"]
        + "/"
        + plot_df["strategy"]
        + "/"
        + plot_df["aug"]
    )
    plt.figure(figsize=(8.0, max(3.5, 0.35 * len(plot_df))), dpi=300)
    y_pos = np.arange(len(plot_df))
    plt.barh(
        y_pos,
        plot_df[mean_col],
        xerr=plot_df[std_col].fillna(0.0),
        color="#2b6cb0",
        alpha=0.88,
        capsize=3,
    )
    plt.yticks(y_pos, plot_df["label"], fontsize=8)
    plt.xlabel(primary_metric.upper())
    plt.title("Experimental Matrix Performance (Mean ± SD across 3 seeds)")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "experimental_matrix_bars.png", dpi=300)
    plt.savefig(fig_dir / "experimental_matrix_bars.pdf", dpi=300)
    plt.close()


def run_statistical_evaluation(cfg: dict[str, Any]) -> dict[str, Path]:
    """Run full statistical aggregation, hypothesis testing, subgroup analysis, and exports."""
    out_root = Path(cfg["paths"]["output_dir"])
    tables_dir = ensure_dir(out_root / "tables")
    fig_dir = ensure_dir(out_root / "figures")

    task_type = str(cfg["experiment"]["task_type"])
    primary_metric = str(cfg["experiment"]["primary_metric"])
    n_boot = int(cfg["stats"]["n_bootstrap"])
    conf = float(cfg["stats"]["confidence_level"])

    all_preds, run_logs = _load_all_runs(cfg)
    group_cols = ["exp", "model", "mode", "strategy", "aug"]

    summary_rows: list[dict[str, Any]] = []
    seed_avg_map: dict[tuple[str, str, str, str, str], pd.DataFrame] = {}

    for key, grp in all_preds.groupby(group_cols, sort=False):
        exp, model, mode, strategy, aug = key
        seed_metrics: list[dict[str, float]] = []
        param_totals, param_trainables, epoch_secs = [], [], []
        gpu_name = "Unknown"

        for seed, sgrp in grp.groupby("seed", sort=True):
            y_true = sgrp["y_true"].to_numpy()
            y_prob = _extract_prob_array(sgrp, task_type)
            thr = float(sgrp["threshold"].iloc[0])
            m = compute_classification_metrics(y_true, y_prob, task_type=task_type, threshold=thr)
            seed_metrics.append(m)

            rid = f"{exp}_{model}_{mode}_{strategy}_{aug}_seed{int(seed)}"
            if rid in run_logs:
                param_totals.append(run_logs[rid]["total_params"])
                param_trainables.append(run_logs[rid]["max_trainable_params"])
                epoch_secs.append(run_logs[rid]["avg_epoch_sec"])
                gpu_name = run_logs[rid]["gpu"]["gpu_name"]

        m_df = pd.DataFrame(seed_metrics)
        avg_df = _average_seed_predictions(grp, task_type=task_type)
        seed_avg_map[key] = avg_df
        pt_est, ci_lo, ci_hi = patient_stratified_bootstrap_ci(
            avg_df, metric_name=primary_metric, task_type=task_type, n_bootstrap=n_boot, confidence=conf
        )

        row: dict[str, Any] = {
            "exp": exp,
            "model": model,
            "mode": mode,
            "strategy": strategy,
            "aug": aug,
            "n_seeds": len(seed_metrics),
            "gpu": gpu_name,
            "total_params_M": round(float(np.mean(param_totals)) / 1e6, 2) if param_totals else float("nan"),
            "trainable_params_M": (
                round(float(np.mean(param_trainables)) / 1e6, 2) if param_trainables else float("nan")
            ),
            "avg_epoch_sec": round(float(np.mean(epoch_secs)), 1) if epoch_secs else float("nan"),
            f"{primary_metric}_ens": pt_est,
            f"{primary_metric}_ci_lo": ci_lo,
            f"{primary_metric}_ci_hi": ci_hi,
        }
        for col in m_df.columns:
            row[f"{col}_mean"] = float(m_df[col].mean())
            row[f"{col}_std"] = float(m_df[col].std(ddof=1)) if len(m_df) > 1 else 0.0
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = tables_dir / "all_experiments_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Pretty formatted IEEEtran tables for Block A and Blocks B/C
    def _pretty_table(sub: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "Exp": sub["exp"],
                "Model": sub["model"],
                "Mode": sub["mode"],
                "Strategy": sub["strategy"],
                "Aug": sub["aug"],
                "Trainable (M)": sub["trainable_params_M"],
                "s/ep": sub["avg_epoch_sec"],
                primary_metric.upper(): [
                    _format_pm(m, s)
                    for m, s in zip(sub[f"{primary_metric}_mean"], sub[f"{primary_metric}_std"])
                ],
                "95% CI (Patient Boot)": [
                    _format_ci(lo, hi)
                    for lo, hi in zip(sub[f"{primary_metric}_ci_lo"], sub[f"{primary_metric}_ci_hi"])
                ],
                "F1": [_format_pm(m, s) for m, s in zip(sub["f1_mean"], sub["f1_std"])],
                "Sens": [
                    _format_pm(m, s) for m, s in zip(sub["sensitivity_mean"], sub["sensitivity_std"])
                ],
                "Spec": [
                    _format_pm(m, s) for m, s in zip(sub["specificity_mean"], sub["specificity_std"])
                ],
            }
        )
        return out

    block_a = summary_df[summary_df["exp"] == "A"]
    if len(block_a) > 0:
        t1 = _pretty_table(block_a)
        tp1_triv = cfg["tp1_baselines"]["trivial"]
        tp1_cls = cfg["tp1_baselines"]["classic"]
        tp1_rows = pd.DataFrame(
            [
                {
                    "Exp": "TP1",
                    "Model": tp1_triv["name"],
                    "Mode": "baseline",
                    "Strategy": "--",
                    "Aug": "--",
                    "Trainable (M)": "--",
                    "s/ep": "--",
                    primary_metric.upper(): f"{tp1_triv['value']:.3f}",
                    "95% CI (Patient Boot)": "--",
                    "F1": "--",
                    "Sens": "--",
                    "Spec": "--",
                },
                {
                    "Exp": "TP1",
                    "Model": tp1_cls["name"],
                    "Mode": "classic",
                    "Strategy": "--",
                    "Aug": "--",
                    "Trainable (M)": "--",
                    "s/ep": "--",
                    primary_metric.upper(): f"{tp1_cls['value']:.3f}",
                    "95% CI (Patient Boot)": "--",
                    "F1": "--",
                    "Sens": "--",
                    "Spec": "--",
                },
            ]
        )
        t1 = pd.concat([tp1_rows, t1], ignore_index=True)
        t1.to_csv(tables_dir / "table1_blockA_transfer.csv", index=False)
        _write_latex_table(
            t1,
            tables_dir / "table1_blockA_transfer.tex",
            caption="Block A transfer learning results compared with TP1 baselines (Mean $\\pm$ SD over 3 seeds; 95\\% CI via patient-level stratified bootstrap, $B=1000$).",
            label="tab:blockA",
        )

    block_bc = summary_df[summary_df["exp"].isin(["B", "C"])]
    if len(block_bc) > 0:
        t2 = _pretty_table(block_bc)
        t2.to_csv(tables_dir / "table2_ablations_BC.csv", index=False)
        _write_latex_table(
            t2,
            tables_dir / "table2_ablations_BC.tex",
            caption="Block B (fine-tuning strategies) and Block C (data augmentation policies) ablation results.",
            label="tab:ablations",
        )

    # Paired hypothesis tests
    def _find_key(
        exp: str | None = None,
        model: str | None = None,
        mode: str | None = None,
        strategy: str | None = None,
        aug: str | None = None,
        family: str | None = None,
    ) -> tuple[str, str, str, str, str] | None:
        sub = summary_df.copy()
        if exp:
            sub = sub[sub["exp"] == exp]
        if model:
            sub = sub[sub["model"] == model]
        if mode:
            sub = sub[sub["mode"] == mode]
        if strategy:
            sub = sub[sub["strategy"] == strategy]
        if aug:
            sub = sub[sub["aug"] == aug]
        if family:
            fam_models = [k for k, v in cfg["models"].items() if v["family"] == family]
            sub = sub[sub["model"].isin(fam_models)]
        if len(sub) == 0:
            return None
        best = sub.sort_values(f"{primary_metric}_mean", ascending=False).iloc[0]
        return (best["exp"], best["model"], best["mode"], best["strategy"], best["aug"])

    def _compare_pair(
        desc: str,
        key_a: tuple[str, str, str, str, str] | None,
        key_b: tuple[str, str, str, str, str] | None,
    ) -> dict[str, Any] | None:
        if key_a is None or key_b is None or key_a == key_b:
            return None
        df_a = seed_avg_map[key_a]
        df_b = seed_avg_map[key_b]
        if task_type == "binary" and primary_metric == "roc_auc":
            merged = df_a[["image_id", "y_true", "y_prob"]].merge(
                df_b[["image_id", "y_prob"]], on="image_id", suffixes=("_a", "_b")
            )
            sa, sb, p_val = delong_roc_test(merged["y_true"].to_numpy(), merged["y_prob_a"], merged["y_prob_b"])
            method = "DeLong"
        else:
            sa, sb, p_val = paired_patient_bootstrap_test(
                df_a, df_b, metric_name=primary_metric, task_type=task_type, n_bootstrap=n_boot
            )
            method = "Paired Patient Bootstrap"
        return {
            "Comparison": desc,
            "Model A": "/".join(key_a),
            "Model B": "/".join(key_b),
            "Metric A": round(sa, 4),
            "Metric B": round(sb, 4),
            "Delta (A-B)": round(sa - sb, 4),
            "Test": method,
            "p_value": p_val,
            "p_formatted": "<0.001" if p_val < 0.001 else f"{p_val:.4f}",
        }

    comparisons: list[dict[str, Any]] = []
    candidate_pairs = [
        ("CNN: Fine-Tune vs Frozen", _find_key(exp="A", family="cnn", mode="finetune"), _find_key(exp="A", family="cnn", mode="frozen")),
        ("DINOv2: Fine-Tune vs Frozen", _find_key(exp="A", family="dinov2", mode="finetune"), _find_key(exp="A", family="dinov2", mode="frozen")),
        ("CNN vs ViT (Fine-Tuned)", _find_key(exp="A", family="cnn", mode="finetune"), _find_key(exp="A", family="vit", mode="finetune")),
        ("DINOv2 vs ViT (Fine-Tuned)", _find_key(exp="A", family="dinov2", mode="finetune"), _find_key(exp="A", family="vit", mode="finetune")),
        ("Medical Pretrain vs Best General (Block A)", _find_key(exp="A", family="medical", mode="finetune"), _find_key(exp="A", family="cnn", mode="finetune")),
        ("Block B: Cosine+Warmup vs Const LR", _find_key(exp="B", strategy="cosine_warmup"), _find_key(exp="B", strategy="const_lr")),
        ("Block B: Gradual/LLRD vs Cosine+Warmup", _find_key(exp="B", strategy="gradual_or_llrd"), _find_key(exp="B", strategy="cosine_warmup")),
        ("Block C: Principal Aug vs None", _find_key(exp="C", aug="principal"), _find_key(exp="C", aug="none")),
        ("Block C: Principal Aug vs Alternativa", _find_key(exp="C", aug="principal"), _find_key(exp="C", aug="alternativa")),
    ]
    for desc, ka, kb in candidate_pairs:
        res = _compare_pair(desc, ka, kb)
        if res is not None:
            comparisons.append(res)

    # Best overall vs TP1 Classic Baseline
    best_overall_row = summary_df.sort_values(f"{primary_metric}_mean", ascending=False).iloc[0]
    best_key = (
        best_overall_row["exp"],
        best_overall_row["model"],
        best_overall_row["mode"],
        best_overall_row["strategy"],
        best_overall_row["aug"],
    )
    tp1_val = float(cfg["tp1_baselines"]["classic"]["value"])
    p_tp1 = baseline_bootstrap_test(
        seed_avg_map[best_key], baseline_value=tp1_val, metric_name=primary_metric, task_type=task_type, n_bootstrap=n_boot
    )
    comparisons.append(
        {
            "Comparison": f"Best DL vs TP1 Classic ({cfg['tp1_baselines']['classic']['name']})",
            "Model A": "/".join(best_key),
            "Model B": cfg["tp1_baselines"]["classic"]["name"],
            "Metric A": round(float(best_overall_row[f"{primary_metric}_ens"]), 4),
            "Metric B": round(tp1_val, 4),
            "Delta (A-B)": round(float(best_overall_row[f"{primary_metric}_ens"]) - tp1_val, 4),
            "Test": "Patient Bootstrap (1-sample)",
            "p_value": p_tp1,
            "p_formatted": "<0.001" if p_tp1 < 0.001 else f"{p_tp1:.4f}",
        }
    )

    tests_df = pd.DataFrame(comparisons)
    tests_df.to_csv(tables_dir / "table3_statistical_tests.csv", index=False)
    _write_latex_table(
        tests_df[["Comparison", "Metric A", "Metric B", "Delta (A-B)", "Test", "p_formatted"]],
        tables_dir / "table3_statistical_tests.tex",
        caption="Paired statistical hypothesis tests (DeLong for ROC-AUC; patient-level bootstrap for other comparisons).",
        label="tab:stats",
    )

    # Stratified Subgroup Analysis on Best Overall Model (and Best Block A Frozen for comparison)
    best_df = seed_avg_map[best_key]
    sub_rows: list[dict[str, Any]] = []
    for sg_name, sg_df in best_df.groupby("subgroup", sort=True):
        if len(sg_df) < 10:
            continue
        pt, lo, hi = patient_stratified_bootstrap_ci(
            sg_df, metric_name=primary_metric, task_type=task_type, n_bootstrap=n_boot, confidence=conf
        )
        m = compute_classification_metrics(
            sg_df["y_true"].to_numpy(),
            _extract_prob_array(sg_df, task_type),
            task_type=task_type,
            threshold=float(sg_df["threshold"].iloc[0]),
        )
        sub_rows.append(
            {
                "Subgroup": str(sg_name),
                "Patients": int(sg_df["patient_id"].nunique()),
                "Images": int(len(sg_df)),
                "Prevalence": f"{sg_df['y_true'].mean():.3f}",
                primary_metric.upper(): f"{pt:.3f} [{lo:.3f}, {hi:.3f}]",
                "F1": f"{m['f1']:.3f}",
                "Sens": f"{m['sensitivity']:.3f}" if not np.isnan(m["sensitivity"]) else "--",
                "Spec": f"{m['specificity']:.3f}" if not np.isnan(m["specificity"]) else "--",
            }
        )
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(tables_dir / "table4_subgroup_analysis.csv", index=False)
    if len(sub_df) > 0:
        _write_latex_table(
            sub_df,
            tables_dir / "table4_subgroup_analysis.tex",
            caption=f"Stratified subgroup evaluation for best model ({'/'.join(best_key)}).",
            label="tab:subgroups",
        )

    _plot_roc_comparison(seed_avg_map, cfg, fig_dir)
    _plot_ablation_bars(summary_df, primary_metric, fig_dir)

    print(f"Exported tables to {tables_dir} and figures to {fig_dir}.")
    return {
        "summary": summary_csv,
        "tests": tables_dir / "table3_statistical_tests.csv",
        "subgroups": tables_dir / "table4_subgroup_analysis.csv",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical evaluation and generate IEEEtran tables.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_statistical_evaluation(cfg)


if __name__ == "__main__":
    main()
