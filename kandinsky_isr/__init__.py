# -*- coding: utf-8 -*-
"""Kandinsky ImageSR 2.0 生成式超分后端（QG-Multipack 自写实现）。

对外只暴露节点封装需要的符号。上游代码的 MIT 版权声明见
LICENSE-UPSTREAM.txt；本目录的代码是为绑定官方 8.1GB 权重而独立编写的，
state_dict 的 key 与形状与官方逐项对齐。

依赖（缺任一依赖时节点封装会给出可操作的中文提示，不拖垮整个插件）：
  - diffusers>=0.41（需含 Kandinsky5* 类）、accelerate、safetensors
  - 可选：gguf（GGUF 量化）、torchao（FP8）、comfy-kitchen（ConvRot）、
    flash-attn（FlashAttention-2）、triton（Inductor 编译）
"""

from .transformer import KandinskyImageSRBakedTransformer3DModel
from .pipeline import KandinskyImageSRPipeline, KandinskyImageSROutput

__all__ = [
    "KandinskyImageSRBakedTransformer3DModel",
    "KandinskyImageSRPipeline",
    "KandinskyImageSROutput",
]
