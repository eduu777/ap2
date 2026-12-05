"""Fine-tuning strategy builders: const_lr, cosine_warmup, and gradual_or_llrd (LP-FT / LLRD)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.models import MedicalVisionModel

VALID_MODES = ("frozen", "finetune")
VALID_STRATEGIES = ("const_lr", "cosine_warmup", "gradual_or_llrd")


@dataclass
class FineTuneController:
    """Manages optimizer, LR scheduler, and epoch-level gradual unfreezing hooks."""

    optimizer: torch.optim.Optimizer
    scheduler: LambdaLR | None
    mode: str
    strategy: str
    gradual_mode: str
    lp_epochs: int
    total_epochs: int
    steps_per_epoch: int
    base_backbone_lr: float
    base_head_lr: float
    weight_decay: float
    warmup_ratio: float
    llrd_decay: float
    _current_unfrozen_stages: int = 0

    def step_batch(self) -> None:
        """Advance batch-level LR scheduler if active."""
        if self.scheduler is not None:
            self.scheduler.step()

    def on_epoch_start(self, epoch: int, model: MedicalVisionModel) -> bool:
        """Update trainable layers for gradual LP-FT unfreezing. Returns True if optimizer rebuilt."""
        if self.mode == "frozen" or self.strategy != "gradual_or_llrd" or self.gradual_mode != "lp_ft":
            return False

        stages = model.get_backbone_stages()
        n_stages = len(stages)
        if epoch < self.lp_epochs:
            target_k = 0
        else:
            ft_epochs = max(1, self.total_epochs - self.lp_epochs)
            progress = (epoch - self.lp_epochs + 1) / ft_epochs
            target_k = min(n_stages, max(1, math.ceil(progress * n_stages)))

        if epoch == 0 or target_k != self._current_unfrozen_stages:
            model.unfreeze_top_k_stages(target_k)
            self._current_unfrozen_stages = target_k
            if epoch > 0:
                # Rebuild optimizer with newly unfrozen parameters and cosine schedule over remaining steps
                param_groups = _build_param_groups(
                    model=model,
                    backbone_lr=self.base_backbone_lr,
                    head_lr=self.base_head_lr,
                    weight_decay=self.weight_decay,
                    use_llrd=False,
                    llrd_decay=self.llrd_decay,
                )
                self.optimizer = AdamW(param_groups)
                remaining_epochs = max(1, self.total_epochs - epoch)
                total_steps = max(1, remaining_epochs * self.steps_per_epoch)
                self.scheduler = _build_cosine_warmup_scheduler(
                    self.optimizer, total_steps=total_steps, warmup_ratio=self.warmup_ratio
                )
                return True
        return False


def _split_weight_decay(params: list[torch.nn.Parameter], lr: float, weight_decay: float) -> list[dict[str, Any]]:
    """Separate bias/1D norm weights from decayed weights."""
    decay, no_decay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def _build_param_groups(
    model: MedicalVisionModel,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    use_llrd: bool,
    llrd_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with optional Layer-Wise LR Decay."""
    groups: list[dict[str, Any]] = []
    head_params = list(model.get_head_module().parameters())
    groups.extend(_split_weight_decay(head_params, lr=head_lr, weight_decay=weight_decay))

    stages = model.get_backbone_stages()
    n_stages = len(stages)
    for idx, stage_params in enumerate(stages):
        depth_from_top = n_stages - idx
        stage_lr = backbone_lr * (llrd_decay ** depth_from_top) if use_llrd else backbone_lr
        groups.extend(_split_weight_decay(stage_params, lr=stage_lr, weight_decay=weight_decay))
    return groups


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def create_finetune_controller(
    model: MedicalVisionModel,
    model_name: str,
    mode: str,
    strategy: str,
    cfg: dict[str, Any],
    steps_per_epoch: int,
) -> FineTuneController:
    """Configure model trainability, AdamW optimizer, and LR schedule for a given mode & strategy."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected {VALID_MODES}.")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Expected {VALID_STRATEGIES}.")

    train_cfg = cfg["training"]
    total_epochs = int(train_cfg["epochs"])
    weight_decay = float(train_cfg["weight_decay"])
    warmup_ratio = float(train_cfg["warmup_ratio"])
    llrd_decay = float(train_cfg["llrd_decay"])
    lp_epochs = int(train_cfg.get("gradual_lp_epochs", 3))
    gradual_mode = str(train_cfg.get("gradual_unfreeze_mode", "lp_ft"))

    model_cfg = cfg["models"][model_name]
    base_backbone_lr = float(model_cfg.get("lr", train_cfg["lr_cnn"]))
    frozen_head_lr = float(train_cfg["lr_frozen_head"])

    if mode == "frozen":
        model.set_backbone_trainable(False)
        base_head_lr = frozen_head_lr
        use_llrd = False
    elif strategy == "gradual_or_llrd" and gradual_mode == "lp_ft":
        model.unfreeze_top_k_stages(0)
        base_head_lr = frozen_head_lr
        use_llrd = False
    elif strategy == "gradual_or_llrd" and gradual_mode == "llrd":
        model.set_backbone_trainable(True)
        base_head_lr = max(base_backbone_lr * 2.0, frozen_head_lr * 0.5)
        use_llrd = True
    else:
        model.set_backbone_trainable(True)
        base_head_lr = base_backbone_lr * 2.0
        use_llrd = False

    param_groups = _build_param_groups(
        model=model,
        backbone_lr=base_backbone_lr,
        head_lr=base_head_lr,
        weight_decay=weight_decay,
        use_llrd=use_llrd,
        llrd_decay=llrd_decay,
    )
    optimizer = AdamW(param_groups)

    total_steps = max(1, total_epochs * steps_per_epoch)
    if mode == "frozen":
        scheduler: LambdaLR | None = _build_cosine_warmup_scheduler(
            optimizer, total_steps=total_steps, warmup_ratio=warmup_ratio
        )
    elif strategy == "const_lr":
        scheduler = None
    elif strategy in ("cosine_warmup", "gradual_or_llrd"):
        init_epochs = lp_epochs if (strategy == "gradual_or_llrd" and gradual_mode == "lp_ft") else total_epochs
        scheduler = _build_cosine_warmup_scheduler(
            optimizer, total_steps=max(1, init_epochs * steps_per_epoch), warmup_ratio=warmup_ratio
        )
    else:
        scheduler = None

    return FineTuneController(
        optimizer=optimizer,
        scheduler=scheduler,
        mode=mode,
        strategy=strategy,
        gradual_mode=gradual_mode,
        lp_epochs=lp_epochs,
        total_epochs=total_epochs,
        steps_per_epoch=steps_per_epoch,
        base_backbone_lr=base_backbone_lr,
        base_head_lr=base_head_lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        llrd_decay=llrd_decay,
    )
