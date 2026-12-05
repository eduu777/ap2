"""Clinical and alternative Albumentations data augmentation policies plus visual grid generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2

from src import ensure_dir, load_config, set_seed
from src.dataset import load_medical_image_rgb, prepare_splits

VALID_POLICIES = ("none", "principal", "alternativa")


def _build_pixel_transforms(
    policy: str,
    image_size: int,
    allow_horizontal_flip: bool,
) -> list[A.BasicTransform]:
    """Construct spatial/intensity transforms prior to normalization."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown augmentation policy '{policy}'. Expected one of {VALID_POLICIES}.")

    if policy == "none":
        return [A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR)]

    transforms: list[A.BasicTransform] = [
        A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR)
    ]

    if policy == "principal":
        # Clinically calibrated: preserves anatomical laterality when allow_horizontal_flip is False
        if allow_horizontal_flip:
            transforms.append(A.HorizontalFlip(p=0.5))
        transforms.extend(
            [
                A.Affine(
                    scale=(0.94, 1.06),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-10.0, 10.0),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.7,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.6),
                A.OneOf(
                    [
                        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    ],
                    p=0.25,
                ),
            ]
        )
        return transforms

    # policy == "alternativa": stronger geometric/elastic + photometric perturbations
    if allow_horizontal_flip:
        transforms.append(A.HorizontalFlip(p=0.5))
    transforms.extend(
        [
            A.Affine(
                scale=(0.82, 1.18),
                translate_percent=(-0.10, 0.10),
                rotate=(-25.0, 25.0),
                shear=(-10.0, 10.0),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.85,
            ),
            A.OneOf(
                [
                    A.ElasticTransform(alpha=40.0, sigma=6.0, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
                    A.GridDistortion(num_steps=5, distort_limit=0.25, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
                ],
                p=0.5,
            ),
            A.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.20, hue=0.05, p=0.75),
            A.GaussNoise(p=0.35),
        ]
    )
    return transforms


def build_transforms(
    policy: str,
    image_size: int,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
    allow_horizontal_flip: bool = False,
    is_train: bool = True,
) -> A.Compose:
    """Build Albumentations pipeline for training or deterministic evaluation."""
    effective_policy = policy if is_train else "none"
    ops = _build_pixel_transforms(
        policy=effective_policy,
        image_size=image_size,
        allow_horizontal_flip=allow_horizontal_flip,
    )
    ops.extend(
        [
            A.Normalize(mean=tuple(mean), std=tuple(std), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops)


def generate_augmentation_grid(
    cfg: dict[str, Any],
    policy: str = "principal",
    n_samples: int = 5,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> Path:
    """Generate a side-by-side figure with 1 original image and n_samples augmented realizations."""
    set_seed(seed)
    df = prepare_splits(cfg)
    train_df = df[df["split"] == "train"]
    pos_df = train_df[train_df["target"] == 1]
    sample_row = pos_df.iloc[0] if len(pos_df) > 0 else train_df.iloc[0]

    raw_img = load_medical_image_rgb(sample_row["image_path"])
    image_size = int(cfg["data"]["image_size"])
    allow_flip = bool(cfg["experiment"].get("allow_horizontal_flip", False))

    resize_only = A.Compose([A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR)])
    aug_only = A.Compose(
        _build_pixel_transforms(policy=policy, image_size=image_size, allow_horizontal_flip=allow_flip)
    )

    orig_resized = resize_only(image=raw_img)["image"]
    samples = [aug_only(image=raw_img)["image"] for _ in range(n_samples)]

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "figures")
    out_file = Path(save_path) if save_path else out_dir / "augmentation_grid.png"

    fig, axes = plt.subplots(1, n_samples + 1, figsize=(3.0 * (n_samples + 1), 3.3), dpi=300)
    axes[0].imshow(orig_resized)
    axes[0].set_title("Original", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    for i, aug_img in enumerate(samples, start=1):
        axes[i].imshow(aug_img)
        axes[i].set_title(f"{policy.capitalize()} #{i}", fontsize=10)
        axes[i].axis("off")

    fig.suptitle(
        f"Data Augmentation Audit ({cfg['experiment']['challenge_name']} — Policy: {policy})",
        fontsize=11,
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight", dpi=300)
    fig.savefig(out_file.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data augmentation visual inspection grid.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--policy", type=str, default="principal", choices=VALID_POLICIES)
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = generate_augmentation_grid(cfg, policy=args.policy, n_samples=args.n_samples, seed=args.seed)
    print(f"Saved augmentation grid to {out}")


if __name__ == "__main__":
    main()
