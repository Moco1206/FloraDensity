"""Official LOCA (Low-Shot Object Counting Network) PyTorch Architecture.

Adapted directly for inference compatibility with the official FSC-147
pre-trained checkpoint `loca_few_shot.pt` from:
    Dukic et al., "A Low-Shot Object Counting Network With Iterative Prototype
    Adaptation", ICCV 2023.
    Official repository: https://github.com/djukicn/loca

Key implementation notes:
- Matches all 393 parameter/buffer keys of `loca_few_shot.pt` (`strict=True`).
- Uses `FrozenBatchNorm2d` inside the ResNet-50 backbone without triggering
  external backbone weight downloads at inference time.
- Supports arbitrary 1..K few-shot exemplar boxes (`K = bboxes.size(1)`) while
  remaining bit-for-bit identical to the reference `K = 3` forward pass.
- Outputs density maps of shape `(B, 1, H, W)` whose raw spatial sum equals
  the predicted object count (no additional scaling factor).
"""

from __future__ import annotations

from typing import Type

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import models
from torchvision.ops import roi_align
from torchvision.ops.misc import FrozenBatchNorm2d


class PositionalEncodingsFixed(nn.Module):
    """Fixed 2D sinusoidal positional encoding matching `djukicn/loca`."""

    def __init__(self, emb_dim: int, temperature: float = 10000.0) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.temperature = temperature

    def _1d_pos_enc(self, mask: Tensor, dim: int) -> Tensor:
        temp = torch.arange(self.emb_dim // 2, device=mask.device, dtype=torch.float32)
        temp = self.temperature ** (2 * temp.div(2, rounding_mode="floor") / self.emb_dim)

        enc = (~mask).cumsum(dim).float().unsqueeze(-1) / temp
        enc = torch.stack([enc[..., 0::2].sin(), enc[..., 1::2].cos()], dim=-1).flatten(-2)
        return enc

    def forward(self, bs: int, h: int, w: int, device: torch.device) -> Tensor:
        mask = torch.zeros(bs, h, w, dtype=torch.bool, requires_grad=False, device=device)
        x = self._1d_pos_enc(mask, dim=2)
        y = self._1d_pos_enc(mask, dim=1)
        return torch.cat([y, x], dim=3).permute(0, 3, 1, 2)


class MLP(nn.Module):
    """Two-layer feed-forward block used inside Transformer & OPE layers."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        activation: Type[nn.Module],
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation()

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class Backbone(nn.Module):
    """Multi-scale ResNet feature extractor (concatenation of layers 2, 3, and 4)."""

    def __init__(
        self,
        name: str = "resnet50",
        dilation: bool = False,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        resnet_fn = getattr(models, name)
        resnet = resnet_fn(
            replace_stride_with_dilation=[False, False, dilation],
            weights=None,
            norm_layer=FrozenBatchNorm2d,
        )
        self.backbone = resnet
        self.reduction = reduction
        self.num_channels = 896 if name in ("resnet18", "resnet34") else 3584

        for param in self.backbone.parameters():
            param.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        size = (x.size(-2) // self.reduction, x.size(-1) // self.reduction)
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        layer2 = self.backbone.layer2(x)
        layer3 = self.backbone.layer3(layer2)
        layer4 = self.backbone.layer4(layer3)

        return torch.cat(
            [
                F.interpolate(feat, size=size, mode="bilinear", align_corners=True)
                for feat in (layer2, layer3, layer4)
            ],
            dim=1,
        )


class TransformerEncoderLayer(nn.Module):
    """Pre-norm / post-norm self-attention encoder layer."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        dropout: float,
        layer_norm_eps: float,
        mlp_factor: int,
        norm_first: bool,
        activation: Type[nn.Module],
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(emb_dim, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(emb_dim, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.self_attn = nn.MultiheadAttention(emb_dim, num_heads, dropout=dropout)
        self.mlp = MLP(emb_dim, mlp_factor * emb_dim, dropout, activation)

    def forward(
        self,
        src: Tensor,
        pos_emb: Tensor,
        src_mask: Tensor | None,
        src_key_padding_mask: Tensor | None,
    ) -> Tensor:
        if self.norm_first:
            src_norm = self.norm1(src)
            q = k = src_norm + pos_emb
            src = src + self.dropout1(
                self.self_attn(
                    query=q,
                    key=k,
                    value=src_norm,
                    attn_mask=src_mask,
                    key_padding_mask=src_key_padding_mask,
                )[0]
            )
            src_norm = self.norm2(src)
            src = src + self.dropout2(self.mlp(src_norm))
        else:
            q = k = src + pos_emb
            src = self.norm1(
                src
                + self.dropout1(
                    self.self_attn(
                        query=q,
                        key=k,
                        value=src,
                        attn_mask=src_mask,
                        key_padding_mask=src_key_padding_mask,
                    )[0]
                )
            )
            src = self.norm2(src + self.dropout2(self.mlp(src)))
        return src


class TransformerEncoder(nn.Module):
    """Stack of TransformerEncoderLayer blocks with final LayerNorm."""

    def __init__(
        self,
        num_layers: int,
        emb_dim: int,
        num_heads: int,
        dropout: float,
        layer_norm_eps: float,
        mlp_factor: int,
        norm_first: bool,
        activation: Type[nn.Module],
        norm: bool,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    emb_dim, num_heads, dropout, layer_norm_eps, mlp_factor, norm_first, activation
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(emb_dim, eps=layer_norm_eps) if norm else nn.Identity()

    def forward(
        self,
        src: Tensor,
        pos_emb: Tensor,
        src_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, pos_emb, src_mask, src_key_padding_mask)
        return self.norm(output)


class IterativeAdaptationLayer(nn.Module):
    """Single OPE iterative prototype adaptation layer."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        dropout: float,
        layer_norm_eps: float,
        mlp_factor: int,
        norm_first: bool,
        activation: Type[nn.Module],
        zero_shot: bool,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.zero_shot = zero_shot

        if not self.zero_shot:
            self.norm1 = nn.LayerNorm(emb_dim, eps=layer_norm_eps)
            self.dropout1 = nn.Dropout(dropout)
            self.self_attn = nn.MultiheadAttention(emb_dim, num_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(emb_dim, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(emb_dim, eps=layer_norm_eps)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.enc_dec_attn = nn.MultiheadAttention(emb_dim, num_heads, dropout=dropout)
        self.mlp = MLP(emb_dim, mlp_factor * emb_dim, dropout, activation)

    @staticmethod
    def with_emb(x: Tensor, emb: Tensor | None) -> Tensor:
        return x if emb is None else x + emb

    def forward(
        self,
        tgt: Tensor,
        appearance: Tensor | None,
        memory: Tensor,
        pos_emb: Tensor,
        query_pos_emb: Tensor,
        tgt_mask: Tensor | None,
        memory_mask: Tensor | None,
        tgt_key_padding_mask: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> Tensor:
        if self.norm_first:
            if not self.zero_shot and appearance is not None:
                tgt_norm = self.norm1(tgt)
                tgt = tgt + self.dropout1(
                    self.self_attn(
                        query=self.with_emb(tgt_norm, query_pos_emb),
                        key=self.with_emb(appearance, query_pos_emb),
                        value=appearance,
                        attn_mask=tgt_mask,
                        key_padding_mask=tgt_key_padding_mask,
                    )[0]
                )
            tgt_norm = self.norm2(tgt)
            tgt = tgt + self.dropout2(
                self.enc_dec_attn(
                    query=self.with_emb(tgt_norm, query_pos_emb),
                    key=memory + pos_emb,
                    value=memory,
                    attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask,
                )[0]
            )
            tgt_norm = self.norm3(tgt)
            tgt = tgt + self.dropout3(self.mlp(tgt_norm))
        else:
            if not self.zero_shot and appearance is not None:
                tgt = self.norm1(
                    tgt
                    + self.dropout1(
                        self.self_attn(
                            query=self.with_emb(tgt, query_pos_emb),
                            key=self.with_emb(appearance, query_pos_emb),
                            value=appearance,
                            attn_mask=tgt_mask,
                            key_padding_mask=tgt_key_padding_mask,
                        )[0]
                    )
                )
            tgt = self.norm2(
                tgt
                + self.dropout2(
                    self.enc_dec_attn(
                        query=self.with_emb(tgt, query_pos_emb),
                        key=memory + pos_emb,
                        value=memory,
                        attn_mask=memory_mask,
                        key_padding_mask=memory_key_padding_mask,
                    )[0]
                )
            )
            tgt = self.norm3(tgt + self.dropout3(self.mlp(tgt)))
        return tgt


class IterativeAdaptationModule(nn.Module):
    """Multi-step iterative prototype adaptation module."""

    def __init__(
        self,
        num_layers: int,
        emb_dim: int,
        num_heads: int,
        dropout: float,
        layer_norm_eps: float,
        mlp_factor: int,
        norm_first: bool,
        activation: Type[nn.Module],
        norm: bool,
        zero_shot: bool,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                IterativeAdaptationLayer(
                    emb_dim, num_heads, dropout, layer_norm_eps, mlp_factor, norm_first, activation, zero_shot
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(emb_dim, eps=layer_norm_eps) if norm else nn.Identity()

    def forward(
        self,
        tgt: Tensor,
        appearance: Tensor | None,
        memory: Tensor,
        pos_emb: Tensor,
        query_pos_emb: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        output = tgt
        outputs: list[Tensor] = []
        for layer in self.layers:
            output = layer(
                output,
                appearance,
                memory,
                pos_emb,
                query_pos_emb,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
            )
            outputs.append(self.norm(output))
        return torch.stack(outputs)


class OPEModule(nn.Module):
    """Object Prototype Extraction (OPE) module fusing shape and appearance queries."""

    def __init__(
        self,
        num_iterative_steps: int,
        emb_dim: int,
        kernel_dim: int,
        num_objects: int,
        num_heads: int,
        reduction: int,
        layer_norm_eps: float,
        mlp_factor: int,
        norm_first: bool,
        activation: Type[nn.Module],
        norm: bool,
        zero_shot: bool,
    ) -> None:
        super().__init__()
        self.num_iterative_steps = num_iterative_steps
        self.zero_shot = zero_shot
        self.kernel_dim = kernel_dim
        self.num_objects = num_objects
        self.emb_dim = emb_dim
        self.reduction = reduction

        if num_iterative_steps > 0:
            self.iterative_adaptation = IterativeAdaptationModule(
                num_layers=num_iterative_steps,
                emb_dim=emb_dim,
                num_heads=num_heads,
                dropout=0.0,
                layer_norm_eps=layer_norm_eps,
                mlp_factor=mlp_factor,
                norm_first=norm_first,
                activation=activation,
                norm=norm,
                zero_shot=zero_shot,
            )

        if not self.zero_shot:
            self.shape_or_objectness = nn.Sequential(
                nn.Linear(2, 64),
                nn.ReLU(),
                nn.Linear(64, emb_dim),
                nn.ReLU(),
                nn.Linear(emb_dim, self.kernel_dim**2 * emb_dim),
            )
        else:
            self.shape_or_objectness = nn.Parameter(
                torch.empty((self.num_objects, self.kernel_dim**2, emb_dim))
            )
            nn.init.normal_(self.shape_or_objectness)

        self.pos_emb = PositionalEncodingsFixed(emb_dim)

    def forward(self, f_e: Tensor, pos_emb: Tensor, bboxes: Tensor) -> Tensor:
        bs = f_e.size(0)
        num_objects = bboxes.size(1) if not self.zero_shot else self.num_objects

        if not self.zero_shot:
            box_hw = torch.zeros(bs, num_objects, 2, device=bboxes.device, dtype=bboxes.dtype)
            box_hw[:, :, 0] = bboxes[:, :, 2] - bboxes[:, :, 0]
            box_hw[:, :, 1] = bboxes[:, :, 3] - bboxes[:, :, 1]
            shape_or_objectness = (
                self.shape_or_objectness(box_hw)
                .reshape(bs, num_objects, self.kernel_dim**2, self.emb_dim)
                .flatten(1, 2)
                .transpose(0, 1)
            )

            batch_idx = (
                torch.arange(bs, device=bboxes.device, dtype=bboxes.dtype)
                .repeat_interleave(num_objects)
                .reshape(-1, 1)
            )
            roi_boxes = torch.cat([batch_idx, bboxes.flatten(0, 1)], dim=1)
            appearance = (
                roi_align(
                    f_e,
                    boxes=roi_boxes,
                    output_size=self.kernel_dim,
                    spatial_scale=1.0 / self.reduction,
                    aligned=True,
                )
                .permute(0, 2, 3, 1)
                .reshape(bs, num_objects * self.kernel_dim**2, -1)
                .transpose(0, 1)
            )
        else:
            shape_or_objectness = (
                self.shape_or_objectness.expand(bs, -1, -1, -1).flatten(1, 2).transpose(0, 1)
            )
            appearance = None

        query_pos_emb = (
            self.pos_emb(bs, self.kernel_dim, self.kernel_dim, f_e.device)
            .flatten(2)
            .permute(2, 0, 1)
            .repeat(num_objects, 1, 1)
        )

        if self.num_iterative_steps > 0:
            memory = f_e.flatten(2).permute(2, 0, 1)
            return self.iterative_adaptation(
                shape_or_objectness, appearance, memory, pos_emb, query_pos_emb
            )

        if appearance is not None:
            return (shape_or_objectness + appearance).unsqueeze(0)
        return shape_or_objectness.unsqueeze(0)


class UpsamplingLayer(nn.Module):
    """Conv3x3 + LeakyReLU + 2x bilinear upsampling block."""

    def __init__(self, in_channels: int, out_channels: int, leaky: bool = True) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU() if leaky else nn.ReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layer(x)


class DensityMapRegressor(nn.Module):
    """Upsampling convolutional decoder producing full-resolution `(B, 1, H, W)` density maps."""

    def __init__(self, in_channels: int, reduction: int) -> None:
        super().__init__()
        if reduction == 8:
            self.regressor = nn.Sequential(
                UpsamplingLayer(in_channels, 128),
                UpsamplingLayer(128, 64),
                UpsamplingLayer(64, 32),
                nn.Conv2d(32, 1, kernel_size=1),
                nn.LeakyReLU(),
            )
        elif reduction == 16:
            self.regressor = nn.Sequential(
                UpsamplingLayer(in_channels, 128),
                UpsamplingLayer(128, 64),
                UpsamplingLayer(64, 32),
                UpsamplingLayer(32, 16),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.LeakyReLU(),
            )
        else:
            raise ValueError(f"Unsupported reduction factor: {reduction}. Expected 8 or 16.")

    def forward(self, x: Tensor) -> Tensor:
        return self.regressor(x)


class LOCA(nn.Module):
    """LOCA few-shot / zero-shot object counting network."""

    def __init__(
        self,
        image_size: int = 512,
        num_encoder_layers: int = 3,
        num_ope_iterative_steps: int = 3,
        num_objects: int = 3,
        emb_dim: int = 256,
        num_heads: int = 8,
        kernel_dim: int = 3,
        backbone_name: str = "resnet50",
        reduction: int = 8,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        mlp_factor: int = 8,
        norm_first: bool = True,
        activation: Type[nn.Module] = nn.GELU,
        norm: bool = True,
        zero_shot: bool = False,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_objects = num_objects
        self.reduction = reduction
        self.kernel_dim = kernel_dim
        self.image_size = image_size
        self.zero_shot = zero_shot
        self.num_heads = num_heads
        self.num_encoder_layers = num_encoder_layers

        self.backbone = Backbone(name=backbone_name, dilation=False, reduction=reduction)
        self.input_proj = nn.Conv2d(self.backbone.num_channels, emb_dim, kernel_size=1)

        if num_encoder_layers > 0:
            self.encoder = TransformerEncoder(
                num_encoder_layers,
                emb_dim,
                num_heads,
                dropout,
                layer_norm_eps,
                mlp_factor,
                norm_first,
                activation,
                norm,
            )

        self.ope = OPEModule(
            num_ope_iterative_steps,
            emb_dim,
            kernel_dim,
            num_objects,
            num_heads,
            reduction,
            layer_norm_eps,
            mlp_factor,
            norm_first,
            activation,
            norm,
            zero_shot,
        )

        self.regression_head = DensityMapRegressor(emb_dim, reduction)
        self.aux_heads = nn.ModuleList(
            [DensityMapRegressor(emb_dim, reduction) for _ in range(num_ope_iterative_steps - 1)]
        )
        self.pos_emb = PositionalEncodingsFixed(emb_dim)

    def forward(self, x: Tensor, bboxes: Tensor) -> tuple[Tensor, list[Tensor]]:
        num_objects = bboxes.size(1) if not self.zero_shot else self.num_objects

        backbone_features = self.backbone(x)
        src = self.input_proj(backbone_features)
        bs, _, h, w = src.size()

        pos_emb = self.pos_emb(bs, h, w, src.device).flatten(2).permute(2, 0, 1)
        src = src.flatten(2).permute(2, 0, 1)

        if self.num_encoder_layers > 0:
            image_features = self.encoder(src, pos_emb, src_key_padding_mask=None, src_mask=None)
        else:
            image_features = src

        f_e = image_features.permute(1, 2, 0).reshape(-1, self.emb_dim, h, w)
        all_prototypes = self.ope(f_e, pos_emb, bboxes)

        outputs: list[Tensor] = []
        for i in range(all_prototypes.size(0)):
            prototypes = (
                all_prototypes[i, ...]
                .permute(1, 0, 2)
                .reshape(bs, num_objects, self.kernel_dim, self.kernel_dim, -1)
                .permute(0, 1, 4, 2, 3)
                .flatten(0, 2)[:, None, ...]
            )

            response_maps = (
                F.conv2d(
                    torch.cat([f_e for _ in range(num_objects)], dim=1).flatten(0, 1).unsqueeze(0),
                    prototypes,
                    bias=None,
                    padding=self.kernel_dim // 2,
                    groups=prototypes.size(0),
                )
                .view(bs, num_objects, self.emb_dim, h, w)
                .max(dim=1)[0]
            )

            if i == all_prototypes.size(0) - 1:
                predicted_dmaps = self.regression_head(response_maps)
            else:
                predicted_dmaps = self.aux_heads[i](response_maps)
            outputs.append(predicted_dmaps)

        return outputs[-1], outputs[:-1]


def build_loca_few_shot() -> LOCA:
    """Instantiate LOCA with the exact hyperparameters of `loca_few_shot.pt`."""
    return LOCA(
        image_size=512,
        num_encoder_layers=3,
        num_ope_iterative_steps=3,
        num_objects=3,
        emb_dim=256,
        num_heads=8,
        kernel_dim=3,
        backbone_name="resnet50",
        reduction=8,
        dropout=0.1,
        layer_norm_eps=1e-5,
        mlp_factor=8,
        norm_first=True,
        activation=nn.GELU,
        norm=True,
        zero_shot=False,
    )
