# -*- coding: utf-8 -*-
"""图像与张量转换（QG-Multipack 自写实现）。

ComfyUI 传入的 IMAGE 已是 [B,H,W,3] 的 [0,1] 浮点张量，ICC/EXIF 处理在
ComfyUI 加载节点里已完成，这里只做 pipeline 需要的张量形状与类型归一。
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps

ICC_RENDERING_INTENT = ImageCms.Intent.RELATIVE_COLORIMETRIC
ICC_GRAY_MODES = ("L", "LA")


def _is_srgb(profile: ImageCms.ImageCmsProfile) -> bool:
    return ImageCms.getProfileDescription(profile).strip().lower().startswith("srgb")


def _apply_icc(image: Image.Image, profile_bytes: bytes) -> Image.Image:
    source = ImageCms.getOpenProfile(io.BytesIO(profile_bytes))
    if _is_srgb(source):
        return image.convert("RGB")
    if image.mode in ICC_GRAY_MODES:
        image = image.convert("L")
    elif image.mode not in ("RGB", "CMYK"):
        image = image.convert("RGB")
    return ImageCms.profileToProfile(
        image, source, ImageCms.createProfile("sRGB"),
        renderingIntent=ICC_RENDERING_INTENT, outputMode="RGB",
    )


def to_srgb(image: Image.Image) -> Image.Image:
    """应用 EXIF 方向并把内嵌 ICC 转到 sRGB；无 profile 时直接转 RGB。"""
    image = ImageOps.exif_transpose(image)
    profile_bytes = image.info.get("icc_profile")
    if not profile_bytes:
        return image.convert("RGB")
    image.load()
    try:
        rgb = _apply_icc(image, profile_bytes)
    except ImageCms.PyCMSError:
        rgb = image.convert("RGB")
    rgb.info.pop("icc_profile", None)
    return rgb


def image_to_tensor(image: Any) -> torch.Tensor:
    """把路径/PIL/NumPy/torch 图像统一成 (1,3,H,W) 的 [0,1] 浮点张量。"""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = to_srgb(opened)
    elif isinstance(image, Image.Image):
        image = to_srgb(image)

    if isinstance(image, Image.Image):
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)
    if isinstance(image, np.ndarray):
        tensor = torch.from_numpy(image)
        if tensor.ndim == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
    elif isinstance(image, torch.Tensor):
        tensor = image.detach()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
    else:
        raise TypeError(f"不支持的图像类型：{type(image).__name__}")

    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError(f"需要单张 RGB 图像 (3,H,W) 或 (1,3,H,W)，得到 {tuple(tensor.shape)}")
    tensor = tensor.float().div(255.0) if tensor.dtype == torch.uint8 else tensor.float()
    if not torch.isfinite(tensor).all():
        raise ValueError("图像含 NaN 或无穷值")
    return tensor.clamp(0.0, 1.0).cpu()


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """(1,3,H,W) 浮点张量 → 8 位 RGB PIL 图。"""
    array = tensor.squeeze(0).mul(255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array, mode="RGB")
