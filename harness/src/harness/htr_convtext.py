"""Self-contained, inference-only HTR-ConvText (ResNet18+MobileViT + ConvText + CTC).

Matches the architecture and state_dict keys of ``DAIR-Group/HTR-ConvText``
(``checkpoints/hands-vnondb.pth``, ``ckpt["state_dict_ema"]``) with:
- ZERO ``timm`` dependency
- ZERO training-only Textual Context Module (TCM)
- Pure visual encoder -> CTC logits ``[B, 128, 162]``

Used only when loading ``hands-vnondb.pth`` directly on CPU or exporting it
to a TCM-stripped ONNX / INT8 ONNX artifact for lightweight deployment.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Any

# Exact HANDS-VNOnDB alphabet from DAIR-Group/HTR-ConvText/data/dataset.py (161 chars + [blank] = 162).
VNOND_ALPHABET: str = (
    ' !"%&()*,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXY'
    'abcdefghijklmnopqrstuvxyz'
    'ÀÁÂÔÚÝàáâãèéêìíòóôõùúýĂăĐđĩũƠơƯư'
    'ạẢảẤấẦầẩẫậắằẳẵặẹẻẽếỀềỂểễỆệỉịọỏỐốỒồổỗộớờỞởỡợụỦủứừửữựỳỷỹ'
)
VNOND_NUM_CLASSES: int = 1 + len(VNOND_ALPHABET)  # 162
HTR_IMG_HEIGHT: int = 64
HTR_IMG_WIDTH: int = 512

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


def is_torch_available() -> bool:
    """Return True when PyTorch is importable in the current environment."""
    return _TORCH_AVAILABLE


if _TORCH_AVAILABLE:

    class _LayerScale(nn.Module):
        """Parameter-compatible replacement for ``timm.layers.LayerScale``."""

        def __init__(self, dim: int, init_values: float = 1e-5, inplace: bool = False) -> None:
            super().__init__()
            self.inplace = inplace
            self.gamma = nn.Parameter(init_values * torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mul_(self.gamma) if self.inplace else x * self.gamma

    class _Mlp(nn.Module):
        """Parameter-compatible replacement for ``timm.models.vision_transformer.Mlp``."""

        def __init__(
            self,
            in_features: int,
            hidden_features: int | None = None,
            out_features: int | None = None,
            act_layer: type[nn.Module] = nn.GELU,
            drop: float = 0.0,
        ) -> None:
            super().__init__()
            out_f = out_features or in_features
            hid_f = hidden_features or in_features
            self.fc1 = nn.Linear(in_features, hid_f)
            self.act = act_layer()
            self.drop1 = nn.Dropout(drop)
            self.norm = nn.Identity()
            self.fc2 = nn.Linear(hid_f, out_f)
            self.drop2 = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop1(x)
            x = self.norm(x)
            x = self.fc2(x)
            x = self.drop2(x)
            return x

    class ConvLayer2d(nn.Module):
        """Matches ``model/layer.py:ConvLayer2d`` (default ``bias=False``)."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int | tuple[int, int],
            stride: int = 1,
            padding: int = 0,
            dilation: int = 1,
            groups: int = 1,
            bias: bool = False,
            use_norm: bool = True,
            use_act: bool = True,
            norm_layer: nn.Module | None = None,
            act_layer: nn.Module | None = None,
        ) -> None:
            super().__init__()
            layers: list[nn.Module] = [
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                    bias=bias,
                )
            ]
            if use_norm:
                layers.append(norm_layer if norm_layer is not None else nn.BatchNorm2d(out_channels))
            if use_act:
                layers.append(act_layer if act_layer is not None else nn.ReLU(inplace=True))
            self.block = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class PosCNN(nn.Module):
        """Matches ``model/layer.py:PosCNN`` (Conditional Positional Encoding / PEG)."""

        def __init__(self, in_chans: int, embed_dim: int | None = None, s: int = 1) -> None:
            super().__init__()
            ed = embed_dim if embed_dim is not None else in_chans
            self.proj = nn.Sequential(
                nn.Conv2d(in_chans, ed, 3, s, 1, bias=True, groups=ed),
            )
            self.s = s

        def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
            B, _, C = x.shape
            cnn_feat = x.transpose(1, 2).view(B, C, H, W)
            if self.s == 1:
                x = self.proj(cnn_feat) + cnn_feat
            else:
                x = self.proj(cnn_feat)
            return x.flatten(2).transpose(1, 2)

    class _MobileViTAttention(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
        ) -> None:
            super().__init__()
            assert dim % num_heads == 0
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = head_dim ** -0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, N, C = x.shape
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, C // self.num_heads)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj_drop(self.proj(x))

    class _MobileViTTransformerBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = False,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            init_values: float | None = None,
            act_layer: type[nn.Module] = nn.GELU,
            norm_layer: type[nn.Module] = nn.LayerNorm,
        ) -> None:
            super().__init__()
            self.norm1 = norm_layer(dim, elementwise_affine=True)
            self.attn = _MobileViTAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
            )
            self.ls1 = _LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
            self.drop_path1 = nn.Identity()

            self.norm2 = norm_layer(dim, elementwise_affine=True)
            self.mlp = _Mlp(
                in_features=dim,
                hidden_features=int(dim * mlp_ratio),
                act_layer=act_layer,
                drop=drop,
            )
            self.ls2 = _LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
            self.drop_path2 = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
            return x

    class MobileViTBlock(nn.Module):
        """Matches ``model/resnet18.py:MobileViTBlock``."""

        def __init__(
            self,
            in_channels: int = 128,
            transformer_dim: int = 128,
            n_transformer_blocks: int = 1,
            head_dim: int = 64,
            attn_dropout: float = 0.0,
            dropout: float = 0.0,
            patch_h: int = 2,
            patch_w: int = 2,
            conv_ksize: int = 3,
            dilation: int = 1,
            no_fusion: bool = True,
        ) -> None:
            super().__init__()
            conv_3x3_in = ConvLayer2d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=conv_ksize,
                stride=1,
                use_norm=True,
                use_act=True,
                dilation=dilation,
                padding=1,
            )
            conv_1x1_in = ConvLayer2d(
                in_channels=in_channels,
                out_channels=transformer_dim,
                kernel_size=1,
                stride=1,
                use_norm=False,
                use_act=False,
            )
            self.local_rep = nn.Sequential()
            self.local_rep.add_module("conv_3x3", conv_3x3_in)
            self.local_rep.add_module("conv_1x1", conv_1x1_in)
            self.pos_pe = PosCNN(in_chans=transformer_dim, embed_dim=transformer_dim)

            assert transformer_dim % head_dim == 0
            num_heads = transformer_dim // head_dim
            global_rep: list[nn.Module] = [
                _MobileViTTransformerBlock(
                    dim=transformer_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    attn_drop=attn_dropout,
                    drop=dropout,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(n_transformer_blocks)
            ]
            global_rep.append(nn.LayerNorm(transformer_dim))
            self.global_rep = nn.Sequential(*global_rep)

            self.conv_proj = ConvLayer2d(
                in_channels=transformer_dim,
                out_channels=in_channels,
                kernel_size=1,
                stride=1,
                use_norm=True,
                use_act=True,
            )
            self.fusion: nn.Module | None = (
                None
                if no_fusion
                else ConvLayer2d(
                    in_channels=2 * in_channels,
                    out_channels=in_channels,
                    kernel_size=conv_ksize,
                    stride=1,
                    padding=1,
                    use_norm=True,
                    use_act=True,
                )
            )
            self.patch_h = patch_h
            self.patch_w = patch_w
            self.patch_area = patch_h * patch_w

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            res = x
            fm = self.local_rep(x)
            batch_size, in_channels, orig_h, orig_w = fm.shape

            new_h = ((orig_h + self.patch_h - 1) // self.patch_h) * self.patch_h
            new_w = ((orig_w + self.patch_w - 1) // self.patch_w) * self.patch_w
            do_interp = new_w != orig_w or new_h != orig_h
            if do_interp:
                fm = F.interpolate(fm, size=(new_h, new_w), mode="bilinear", align_corners=False)

            num_patch_h = new_h // self.patch_h
            num_patch_w = new_w // self.patch_w
            num_patches = num_patch_h * num_patch_w

            patches = (
                fm.reshape(batch_size * in_channels * num_patch_h, self.patch_h, num_patch_w, self.patch_w)
                .transpose(1, 2)
                .reshape(batch_size, in_channels, num_patches, self.patch_area)
                .transpose(1, 3)
                .reshape(batch_size * self.patch_area, num_patches, -1)
            )

            for j, layer in enumerate(self.global_rep):
                patches = layer(patches)
                if j == 0:
                    patches = self.pos_pe(patches, num_patch_h, num_patch_w)

            channels = patches.shape[-1]
            fm = (
                patches.contiguous()
                .view(batch_size, self.patch_area, num_patches, channels)
                .transpose(1, 3)
                .reshape(batch_size * channels * num_patch_h, num_patch_w, self.patch_h, self.patch_w)
                .transpose(1, 2)
                .reshape(batch_size, channels, num_patch_h * self.patch_h, num_patch_w * self.patch_w)
            )
            if do_interp:
                fm = F.interpolate(fm, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

            fm = self.conv_proj(fm)
            if self.fusion is not None:
                fm = self.fusion(torch.cat((res, fm), dim=1))
            return fm

    class BasicBlock(nn.Module):
        """Matches ``model/resnet18.py:BasicBlock``."""

        expansion = 1

        def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int | tuple[int, int] = 1,
            downsample: nn.Module | None = None,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes, eps=1e-05)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                residual = self.downsample(x)
            return self.relu(out + residual)

    class ResNet18(nn.Module):
        """Matches ``model/resnet18.py:ResNet18`` (ResNet-18 + 3 MobileViT blocks)."""

        def __init__(self, nb_feat: int = 512) -> None:
            super().__init__()
            self.inplanes = nb_feat // 4
            self.conv1 = nn.Conv2d(1, nb_feat // 4, kernel_size=3, stride=(2, 1), padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(nb_feat // 4, eps=1e-05)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=(2, 1), padding=1)

            self.layer1 = self._make_layer(BasicBlock, nb_feat // 4, 2, stride=(2, 1))
            self.mobilevit_block1 = MobileViTBlock(
                in_channels=nb_feat // 4,
                transformer_dim=nb_feat // 4,
                n_transformer_blocks=1,
                head_dim=64,
                patch_h=2,
                patch_w=2,
                conv_ksize=3,
                dilation=1,
                no_fusion=True,
            )
            self.layer2 = self._make_layer(BasicBlock, nb_feat // 2, 2, stride=2)
            self.mobilevit_block2 = MobileViTBlock(
                in_channels=nb_feat // 2,
                transformer_dim=nb_feat // 2,
                n_transformer_blocks=1,
                head_dim=64,
                patch_h=2,
                patch_w=2,
                conv_ksize=3,
                dilation=1,
                no_fusion=True,
            )
            self.layer3 = self._make_layer(BasicBlock, nb_feat, 2, stride=2)
            self.mobilevit_block3 = MobileViTBlock(
                in_channels=nb_feat,
                transformer_dim=nb_feat,
                n_transformer_blocks=1,
                head_dim=64,
                patch_h=2,
                patch_w=2,
                conv_ksize=3,
                dilation=1,
                no_fusion=True,
            )

        def _make_layer(
            self,
            block: type[BasicBlock],
            planes: int,
            blocks: int,
            stride: int | tuple[int, int] = 1,
        ) -> nn.Sequential:
            downsample = None
            if stride != 1 or self.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes * block.expansion, eps=1e-05),
                )
            layers: list[nn.Module] = [block(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.inplanes, planes, 1, None))
            return nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.mobilevit_block1(self.layer1(x))
            x = self.mobilevit_block2(self.layer2(x))
            x = self.mobilevit_block3(self.layer3(x))
            return self.maxpool(x)

    class RelativePositionBias1D(nn.Module):
        def __init__(self, num_heads: int, max_rel_positions: int = 128) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.max_rel_positions = max(1, int(max_rel_positions))
            self.bias = nn.Embedding(2 * self.max_rel_positions - 1, num_heads)
            nn.init.zeros_(self.bias.weight)

        def forward(self, seq_len: int) -> torch.Tensor:
            coords = torch.arange(seq_len, device=self.bias.weight.device)
            rel = (coords[:, None] - coords[None, :]).clamp(
                -self.max_rel_positions + 1,
                self.max_rel_positions - 1,
            ) + (self.max_rel_positions - 1)
            return self.bias(rel).permute(2, 0, 1).unsqueeze(0)

    class RelPosAttention(nn.Module):
        def __init__(
            self,
            dim: int,
            num_patches: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
        ) -> None:
            super().__init__()
            assert dim % num_heads == 0
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = head_dim ** -0.5
            self.rel_pos_bias = RelativePositionBias1D(
                num_heads=num_heads,
                max_rel_positions=max(1, int(num_patches)),
            )
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, N, C = x.shape
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, C // self.num_heads)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * self.scale + self.rel_pos_bias(N)
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj_drop(self.proj(x))

    class FeedForward(nn.Module):
        def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.lin1 = nn.Linear(dim, hidden_dim)
            self.act = nn.SiLU()
            self.lin2 = nn.Linear(hidden_dim, dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(self.lin2(self.act(self.lin1(x))))

    class ConvModule(nn.Module):
        def __init__(
            self,
            dim: int,
            kernel_size: int = 7,
            dropout: float = 0.1,
            expansion: float = 1.0,
        ) -> None:
            super().__init__()
            hidden = int(round(dim * expansion))
            self.pw1 = nn.Conv1d(dim, hidden, kernel_size=1, bias=True)
            self.act1 = nn.SiLU()
            self.dw = nn.Conv1d(
                hidden,
                hidden,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=hidden,
                bias=True,
            )
            self.gn = nn.GroupNorm(1, hidden, eps=1e-5)
            self.act2 = nn.SiLU()
            self.pw2 = nn.Conv1d(hidden, dim, kernel_size=1, bias=True)
            self.dropout = nn.Dropout(dropout)
            self.drop_path = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = x.transpose(1, 2)
            z = self.pw2(self.act2(self.gn(self.dw(self.act1(self.pw1(z))))))
            return self.drop_path(self.dropout(z).transpose(1, 2))

    class Downsample1D(nn.Module):
        def __init__(self, dim: int, kernel_size: int = 3, stride: int = 2) -> None:
            super().__init__()
            self.dw = nn.Conv1d(
                dim, dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=dim, bias=False
            )
            self.pw = nn.Conv1d(dim, dim, kernel_size=1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pw(self.dw(x.transpose(1, 2))).transpose(1, 2)

    class Upsample1D(nn.Module):
        def __init__(self, dim: int, mode: str = "nearest") -> None:
            super().__init__()
            assert mode in ("nearest", "linear")
            self.mode = mode
            self.proj = nn.Conv1d(dim, dim, kernel_size=1, bias=True)

        def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
            z = x.transpose(1, 2)
            if self.mode == "nearest":
                z = F.interpolate(z, size=target_len, mode="nearest")
            else:
                z = F.interpolate(z, size=target_len, mode="linear", align_corners=False)
            return self.proj(z).transpose(1, 2)

    class ConvTextBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int,
            num_patches: int,
            mlp_ratio: float = 4.0,
            dropout: float = 0.1,
            conv_kernel_size: int = 7,
            conv_expansion: float = 1.0,
            norm_layer: Any = None,
            layerscale_init: float = 1e-5,
        ) -> None:
            super().__init__()
            nl = norm_layer or partial(nn.LayerNorm, eps=1e-6)
            ff_hidden = int(dim * mlp_ratio)
            self.attn = RelPosAttention(dim, num_patches, num_heads=num_heads, qkv_bias=True, attn_drop=dropout, proj_drop=dropout)
            self.ffn1 = FeedForward(dim, ff_hidden, dropout=dropout)
            self.conv = ConvModule(dim, kernel_size=conv_kernel_size, dropout=dropout, expansion=conv_expansion)
            self.ffn2 = FeedForward(dim, ff_hidden, dropout=dropout)

            self.postln_attn = nl(dim, elementwise_affine=True)
            self.postln_ffn1 = nl(dim, elementwise_affine=True)
            self.postln_conv = nl(dim, elementwise_affine=True)
            self.postln_ffn2 = nl(dim, elementwise_affine=True)

            self.dp_attn = nn.Identity()
            self.dp_ffn1 = nn.Identity()
            self.dp_conv = nn.Identity()
            self.dp_ffn2 = nn.Identity()

            self.ls_attn = _LayerScale(dim, init_values=layerscale_init)
            self.ls_ffn1 = _LayerScale(dim, init_values=layerscale_init)
            self.ls_conv = _LayerScale(dim, init_values=layerscale_init)
            self.ls_ffn2 = _LayerScale(dim, init_values=layerscale_init)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.postln_attn(x + self.ls_attn(self.dp_attn(self.attn(x))))
            x = self.postln_ffn1(x + self.ls_ffn1(0.5 * self.dp_ffn1(self.ffn1(x))))
            x = self.postln_conv(x + self.ls_conv(self.dp_conv(self.conv(x))))
            x = self.postln_ffn2(x + self.ls_ffn2(0.5 * self.dp_ffn2(self.ffn2(x))))
            return x

    class HTRConvTextInference(nn.Module):
        """Pure visual-encoder + CTC head inference model (no TCM, no masking)."""

        def __init__(
            self,
            nb_cls: int = VNOND_NUM_CLASSES,
            img_size: tuple[int, int] = (HTR_IMG_HEIGHT, HTR_IMG_WIDTH),
            embed_dim: int = 512,
            depth: int = 8,
            num_heads: int = 8,
            mlp_ratio: float = 4.0,
            conv_kernel_size: int = 7,
            dropout: float = 0.0,
            down_after: int = 3,
            up_after: int = 7,
            ds_kernel: int = 3,
            max_seq_len: int = 128,
            upsample_mode: str = "nearest",
        ) -> None:
            super().__init__()
            self.img_size = img_size
            self.embed_dim = embed_dim
            self.max_rel_pos = int(max_seq_len)
            self.patch_embed = ResNet18(embed_dim)
            # Retained purely for strict state_dict compatibility with hands-vnondb.pth;
            # never used during inference forward().
            self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

            nl = partial(nn.LayerNorm, eps=1e-6)
            self.blocks = nn.ModuleList(
                [
                    ConvTextBlock(
                        embed_dim,
                        num_heads,
                        self.max_rel_pos,
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        conv_kernel_size=conv_kernel_size,
                        conv_expansion=1.0,
                        norm_layer=nl,
                        layerscale_init=1e-5,
                    )
                    for _ in range(depth)
                ]
            )
            self.norm = nl(embed_dim, elementwise_affine=True)
            self.head = nn.Linear(embed_dim, nb_cls)
            self.down_after = down_after
            self.up_after = up_after
            self.down1 = Downsample1D(embed_dim, kernel_size=ds_kernel)
            self.up1 = Upsample1D(embed_dim, mode=upsample_mode)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return CTC logits of shape ``[B, 128, nb_cls]`` for input ``[B, 1, 64, 512]``."""
            feat = self.patch_embed(x)
            B, C, _, _ = feat.shape
            seq = feat.view(B, C, -1).permute(0, 2, 1)

            skip_hi: torch.Tensor | None = None
            for i, blk in enumerate(self.blocks, 1):
                seq = blk(seq)
                if i == self.down_after:
                    skip_hi = seq
                    if (seq.size(1) % 2) == 1:
                        seq = torch.cat([seq, seq[:, -1:, :]], dim=1)
                    seq = self.down1(seq)
                if i == self.up_after:
                    assert skip_hi is not None
                    seq = self.up1(seq, target_len=skip_hi.size(1))
                    seq = seq + skip_hi

            return self.head(self.norm(seq))


def create_htr_convtext_model(
    nb_cls: int = VNOND_NUM_CLASSES,
    img_size: tuple[int, int] = (HTR_IMG_HEIGHT, HTR_IMG_WIDTH),
) -> Any:
    """Instantiate the TCM-free inference-only HTR-ConvText model."""
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required to instantiate HTRConvTextInference from hands-vnondb.pth. "
            "Install `torch` or export to ONNX (`htr_convtext_vnondb_int8.onnx`)."
        )
    return HTRConvTextInference(nb_cls=nb_cls, img_size=img_size)


def load_htr_convtext_checkpoint(
    checkpoint_path: Path,
    *,
    nb_cls: int = VNOND_NUM_CLASSES,
    num_threads: int = 2,
) -> Any:
    """Load ``hands-vnondb.pth`` strictly into the inference-only encoder+CTC model."""
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required to load hands-vnondb.pth. "
            "Install `torch` or convert the checkpoint to ONNX first."
        )
    torch.set_num_threads(max(1, int(num_threads)))
    model = create_htr_convtext_model(nb_cls=nb_cls)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict_ema" in ckpt:
        raw_sd = ckpt["state_dict_ema"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        raw_sd = ckpt["model"]
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    clean_sd: OrderedDict[str, Any] = OrderedDict()
    for k, v in raw_sd.items():
        # Strip DDP prefix and drop any training-only TCM keys if ever present.
        nk = k.replace("module.", "")
        if "tcm" in nk.lower():
            continue
        clean_sd[nk] = v

    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def export_htr_convtext_to_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    *,
    quantize_int8_path: Path | None = None,
    nb_cls: int = VNOND_NUM_CLASSES,
    opset_version: int = 17,
) -> Path:
    """Export ``hands-vnondb.pth`` (TCM stripped) to ONNX and optionally INT8-quantize it."""
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required to export HTR-ConvText to ONNX.")
    model = load_htr_convtext_checkpoint(checkpoint_path, nb_cls=nb_cls, num_threads=2)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.ones((1, 1, HTR_IMG_HEIGHT, HTR_IMG_WIDTH), dtype=torch.float32)

    import inspect

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["image"],
        "output_names": ["logits"],
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }
    # PyTorch 2.9+ defaults to dynamo=True (requires onnxscript and deprecates dynamic_axes).
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            **export_kwargs,
        )

    if quantize_int8_path is not None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        qpath = Path(quantize_int8_path)
        qpath.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(qpath),
            weight_type=QuantType.QUInt8,
        )
        return qpath
    return onnx_path


__all__ = [
    "VNOND_ALPHABET",
    "VNOND_NUM_CLASSES",
    "HTR_IMG_HEIGHT",
    "HTR_IMG_WIDTH",
    "is_torch_available",
    "create_htr_convtext_model",
    "load_htr_convtext_checkpoint",
    "export_htr_convtext_to_onnx",
]
