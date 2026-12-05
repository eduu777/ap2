"""Unified model wrappers for timm CNN/ViT/DINOv2, HuggingFace medical models, and TorchXRayVision."""

from __future__ import annotations

import inspect
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class HFVisionClassifier(nn.Module):
    """Wrapper around HuggingFace vision encoders (e.g., microsoft/rad-dino) with linear head."""

    def __init__(self, model_id: str, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_id)
        else:
            hf_cfg = AutoConfig.from_pretrained(model_id)
            self.encoder = AutoModel.from_config(hf_cfg)

        hidden_size = getattr(self.encoder.config, "hidden_size", None)
        if hidden_size is None:
            hidden_sizes = getattr(self.encoder.config, "hidden_sizes", None)
            hidden_size = hidden_sizes[-1] if hidden_sizes else 768

        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, num_classes)
        self._supports_interp = "interpolate_pos_encoding" in inspect.signature(self.encoder.forward).parameters

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        kwargs: dict[str, Any] = {"pixel_values": x}
        if self._supports_interp:
            kwargs["interpolate_pos_encoding"] = True
        out = self.encoder(**kwargs)
        if hasattr(out, "last_hidden_state"):
            return self.norm(out.last_hidden_state[:, 0])
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return self.norm(out.pooler_output)
        raise RuntimeError("HuggingFace encoder output lacks last_hidden_state and pooler_output.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)


class TXRVClassifier(nn.Module):
    """Wrapper around TorchXRayVision DenseNet adapting 3-channel ImageNet-normalized inputs."""

    def __init__(self, model_id: str, num_classes: int) -> None:
        super().__init__()
        import torchxrayvision as xrv

        self.backbone = xrv.models.DenseNet(weights=model_id)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Linear(in_features, num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _to_txrv_range(self, x: torch.Tensor) -> torch.Tensor:
        # Invert ImageNet normalization back to [0, 1], convert to 1-ch, then scale to [-1024, 1024]
        img_01 = torch.clamp(x * self.std + self.mean, 0.0, 1.0)
        gray = img_01.mean(dim=1, keepdim=True)
        return (gray * 2048.0) - 1024.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        txrv_in = self._to_txrv_range(x)
        feats = self.backbone.features(txrv_in)
        out = F.relu(feats, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        return self.head(out)


class MedicalVisionModel(nn.Module):
    """Unified classification model interface exposing freeze/unfreeze and ordered layer groups."""

    def __init__(
        self,
        model_name: str,
        model_cfg: dict[str, Any],
        num_classes: int,
        image_size: int = 224,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.backend = model_cfg["backend"]
        self.model_id = model_cfg["model_id"]
        self.family = model_cfg["family"]
        self.num_classes = num_classes
        self.image_size = image_size

        if self.backend == "timm":
            create_kwargs: dict[str, Any] = {
                "pretrained": pretrained,
                "num_classes": num_classes,
            }
            if self.family in ("vit", "dinov2"):
                create_kwargs["img_size"] = image_size
                if self.family == "dinov2":
                    create_kwargs["dynamic_img_size"] = True
            try:
                self.net = timm.create_model(self.model_id, **create_kwargs)
            except TypeError:
                create_kwargs.pop("dynamic_img_size", None)
                create_kwargs.pop("img_size", None)
                self.net = timm.create_model(self.model_id, **create_kwargs)
        elif self.backend == "hf":
            self.net = HFVisionClassifier(self.model_id, num_classes=num_classes, pretrained=pretrained)
        elif self.backend == "txrv":
            self.net = TXRVClassifier(self.model_id, num_classes=num_classes)
        else:
            raise ValueError(f"Unsupported backend '{self.backend}' for model '{model_name}'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_head_module(self) -> nn.Module:
        """Return the final classification head module."""
        if self.backend in ("hf", "txrv"):
            return self.net.head
        if hasattr(self.net, "get_classifier"):
            clf = self.net.get_classifier()
            if isinstance(clf, nn.Module):
                return clf
        for attr in ("head", "classifier", "fc"):
            mod = getattr(self.net, attr, None)
            if isinstance(mod, nn.Module):
                return mod
        raise RuntimeError(f"Could not locate classification head for {self.model_name}.")

    def get_backbone_stages(self) -> list[list[nn.Parameter]]:
        """Return parameter groups ordered from earliest (bottom) to deepest (top), excluding head."""
        head_params = {id(p) for p in self.get_head_module().parameters()}

        # Attempt structured stage/block extraction for ViTs, ConvNeXt, and Swin
        stages: list[list[nn.Parameter]] = []
        if self.backend == "hf":
            enc = self.net.encoder
            if hasattr(enc, "embeddings"):
                stages.append([p for p in enc.embeddings.parameters() if id(p) not in head_params])
            if hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):
                for layer in enc.encoder.layer:
                    stages.append([p for p in layer.parameters() if id(p) not in head_params])
        elif self.backend == "timm":
            if hasattr(self.net, "blocks"):  # ViT / DINOv2
                stem = []
                for attr in ("patch_embed", "cls_token", "pos_embed", "pos_drop"):
                    obj = getattr(self.net, attr, None)
                    if isinstance(obj, nn.Module):
                        stem.extend(list(obj.parameters()))
                    elif isinstance(obj, nn.Parameter):
                        stem.append(obj)
                if stem:
                    stages.append(stem)
                for blk in self.net.blocks:
                    stages.append(list(blk.parameters()))
            elif hasattr(self.net, "stages"):  # ConvNeXt
                if hasattr(self.net, "stem"):
                    stages.append(list(self.net.stem.parameters()))
                for st in self.net.stages:
                    stages.append(list(st.parameters()))
            elif hasattr(self.net, "layers"):  # Swin
                if hasattr(self.net, "patch_embed"):
                    stages.append(list(self.net.patch_embed.parameters()))
                for lyr in self.net.layers:
                    stages.append(list(lyr.parameters()))

        # Capture any remaining non-head parameters (norms, pooling layers, CNN fallback)
        captured = {id(p) for grp in stages for p in grp} | head_params
        remaining = [p for p in self.net.parameters() if id(p) not in captured]
        if not stages:
            # Generic fallback: chunk non-head parameters into 4 balanced depth stages
            n_chunks = 4
            chunk_size = max(1, (len(remaining) + n_chunks - 1) // n_chunks)
            stages = [remaining[i : i + chunk_size] for i in range(0, len(remaining), chunk_size)]
        elif remaining:
            stages.append(remaining)

        return [grp for grp in stages if len(grp) > 0]

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze all backbone parameters while keeping head trainable."""
        head_ids = {id(p) for p in self.get_head_module().parameters()}
        for p in self.parameters():
            if id(p) in head_ids:
                p.requires_grad = True
            else:
                p.requires_grad = trainable

    def unfreeze_top_k_stages(self, k: int) -> None:
        """Freeze entire backbone then unfreeze the top k stages plus head."""
        self.set_backbone_trainable(False)
        if k <= 0:
            return
        stages = self.get_backbone_stages()
        for stage in stages[-k:]:
            for p in stage:
                p.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        """Return total and currently trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": int(total), "trainable_params": int(trainable)}


def build_model(
    model_name: str,
    cfg: dict[str, Any],
    pretrained: bool = True,
) -> MedicalVisionModel:
    """Instantiate a MedicalVisionModel from the configuration registry."""
    registry = cfg["models"]
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(registry.keys())}")
    num_classes = int(cfg["experiment"]["num_classes"])
    image_size = int(cfg["data"]["image_size"])
    return MedicalVisionModel(
        model_name=model_name,
        model_cfg=registry[model_name],
        num_classes=num_classes,
        image_size=image_size,
        pretrained=pretrained,
    )
