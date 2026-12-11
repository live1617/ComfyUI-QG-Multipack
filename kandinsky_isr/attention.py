# -*- coding: utf-8 -*-
"""注意力后端选择：FlashAttention-2 不可用时回退到 PyTorch SDPA。"""

from __future__ import annotations

from enum import Enum
from typing import Protocol

import torch


class AttentionBackend(str, Enum):
    AUTO = "auto"
    FLASH = "flash"
    FLASH3 = "flash3"
    NATIVE = "native"


class AttentionConfigurable(Protocol):
    def set_attention_backend(self, backend: str) -> None: ...


def configure_attention(
    transformer: AttentionConfigurable, backend: AttentionBackend, device: torch.device
) -> AttentionBackend:
    """切换 transformer 的注意力后端，返回实际生效的后端。"""
    if backend is AttentionBackend.FLASH and device.type != "cuda":
        raise ValueError(f"FlashAttention-2 需要 CUDA 设备，得到 {device}")
    if backend is AttentionBackend.FLASH3:
        if device.type != "cuda":
            raise ValueError(f"FlashAttention-3 需要 CUDA 设备，得到 {device}")
        transformer.set_attention_backend("_flash_3_hub")
        return backend
    if backend is AttentionBackend.AUTO:
        return try_flash_or_native(transformer, device)
    transformer.set_attention_backend(backend.value)
    return backend


def try_flash_or_native(transformer: AttentionConfigurable, device: torch.device) -> AttentionBackend:
    """CUDA 上优先 FlashAttention-2，不可用则退回 SDPA。"""
    if device.type == "cuda":
        try:
            transformer.set_attention_backend(AttentionBackend.FLASH.value)
        except RuntimeError:
            pass
        else:
            return AttentionBackend.FLASH
    transformer.set_attention_backend(AttentionBackend.NATIVE.value)
    return AttentionBackend.NATIVE
