# -*- coding: utf-8 -*-
"""Kandinsky ImageSR transformer 的量化权重加载：GGUF / ConvRot / TorchAO FP8。

自写实现，读取官方量化文件的 metadata 与 tensor 布局；本机缺少 gguf/
comfy-kitchen/torchao 时对应分支会给出明确中文提示（静态可检查）。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .transformer import KandinskyImageSRBakedTransformer3DModel
from .pipeline import KandinskyImageSRPipeline

GGUF_ARCHITECTURE = "kandinsky-imagesr"
GGUF_CONFIG = f"{GGUF_ARCHITECTURE}.transformer_config"
CONVROT_GROUP_SIZES = (4, 16, 64, 256, 1024)
W4A8_FORMAT = "asym_w4a8_int8"
_CONVROT_TENSORS = {
    "int8_tensorwise": ("weight_scale",),
    W4A8_FORMAT: ("weight_s_rel", "weight_s_channel", "weight_codebook"),
}


def gguf_config(config) -> str:
    """量化文件里内嵌 config 的规范化 JSON（忽略下划线开头的私有字段）。"""
    return json.dumps({key: value for key, value in config.items() if not key.startswith("_")}, sort_keys=True)


def image_sr_linear_weights(transformer: KandinskyImageSRBakedTransformer3DModel) -> set[str]:
    """可被量化的 block 内 Linear 权重集合（排除 FP32 保留模块）。"""
    return {
        f"{name}.weight"
        for name, module in transformer.named_modules()
        if isinstance(module, nn.Linear)
        and name.startswith("visual_transformer_blocks.")
        and not any(part in transformer._keep_in_fp32_modules for part in name.split("."))
    }


def _load_gguf_transformer(model: str | dict, weights: Path, device: torch.device):
    try:
        import gguf
        from accelerate import init_empty_weights
        from diffusers.models.model_loading_utils import load_gguf_checkpoint
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
    except ImportError as exc:
        raise RuntimeError("加载 GGUF 需要安装 gguf 与匹配版本的 diffusers（请用 ComfyUI 的 Python）。") from exc

    cls = KandinskyImageSRBakedTransformer3DModel
    config = model if isinstance(model, dict) else cls.load_config(model, subfolder="transformer")
    reader = gguf.GGUFReader(weights)
    architecture = reader.get_field("general.architecture")
    stored_config = reader.get_field(GGUF_CONFIG)
    if architecture is None or architecture.contents() != GGUF_ARCHITECTURE:
        raise ValueError(f"{weights} 不是 Kandinsky ImageSR 的 GGUF 文件。")
    if stored_config is None or stored_config.contents() != gguf_config(config):
        raise ValueError("GGUF transformer 配置与基础 ImageSR 模型不一致。")
    del reader

    with init_empty_weights(include_buffers=False):
        transformer = cls.from_config(config)
    expected = transformer.state_dict()
    tensors = load_gguf_checkpoint(str(weights), return_tensors=True)
    if tensors.keys() != expected.keys():
        raise ValueError("GGUF 张量名与 ImageSR transformer 不匹配。")

    for name, value in tensors.items():
        if isinstance(value, GGUFParameter):
            owner, _, attr = name.rpartition(".")
            original = transformer.get_submodule(owner)
            if attr != "weight" or not isinstance(original, nn.Linear) or value.quant_shape != expected[name].shape:
                raise ValueError(f"GGUF 张量 {name!r} 与 transformer 线性层不匹配。")
            parent, _, child = owner.rpartition(".")
            replacement = GGUFLinear(
                original.in_features, original.out_features,
                bias=original.bias is not None, compute_dtype=torch.bfloat16, device="meta",
            )
            replacement.requires_grad_(False)
            replacement.weight = value.to(device)
            transformer.get_submodule(parent).set_submodule(child, replacement)
            tensors[name] = replacement.weight
        else:
            keep_fp32 = any(key in name.split(".") for key in cls._keep_in_fp32_modules)
            dtype = torch.float32 if keep_fp32 else torch.bfloat16
            tensors[name] = value.to(device=device, dtype=dtype)
    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.to(device=device).requires_grad_(False).eval()


class _ConvRotLinear(nn.Linear):
    """独立推理时把 CUDA 12 回退限制在本层。"""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        from comfy_kitchen import registry

        with registry.use_backend(self.backend):
            return super().forward(input)


def _load_convrot_transformer(model: str | dict, weights: Path, device: torch.device, *, execution_device=None):
    from accelerate import init_empty_weights
    from safetensors import safe_open

    try:
        from comfy_kitchen import registry
        from comfy_kitchen.tensor import QuantizedTensor
    except ImportError as error:
        raise RuntimeError("ImageSR ConvRot 需要 comfy-kitchen（请安装 kandinsky-image-sr[convrot]）。") from error

    cls = KandinskyImageSRBakedTransformer3DModel
    config = model if isinstance(model, dict) else cls.load_config(model, subfolder="transformer")
    with init_empty_weights(include_buffers=False):
        transformer = cls.from_config(config)
    expected = transformer.state_dict()
    quantizable = image_sr_linear_weights(transformer)
    cuda_version = torch.version.cuda
    use_reference = bool(cuda_version and int(cuda_version.split(".")[0]) < 13 and registry.is_available("cuda"))
    tensors = {}
    with safe_open(weights, framework="pt", device="cpu") as state:
        if (state.metadata() or {}).get(GGUF_CONFIG) != gguf_config(config):
            raise ValueError("ConvRot 权重必须包含匹配的基础 ImageSR transformer 配置。")
        keys = set(state.keys())
        layers = {}
        extra = set()
        for key in keys:
            if not key.endswith(".comfy_quant"):
                continue
            layer = key.removesuffix(".comfy_quant")
            marker = state.get_tensor(key)
            if marker.dtype != torch.uint8 or marker.ndim != 1 or marker.numel() > 4096:
                raise ValueError(f"{layer} 的 ConvRot 元数据无效。")
            try:
                quant = json.loads(bytes(marker.tolist()))
            except ValueError as error:
                raise ValueError(f"{layer} 的 ConvRot 元数据无效。") from error
            if not isinstance(quant, dict) or not isinstance(quant.get("format"), str):
                raise ValueError(f"{layer} 的 ConvRot 元数据无效。")
            layout = quant["format"]
            if layout not in _CONVROT_TENSORS:
                raise ValueError(f"{layer} 的 ConvRot 格式不支持：{layout!r}")
            layers[f"{layer}.weight"] = quant
            extra.add(key)
            extra.update(f"{layer}.{suffix}" for suffix in _CONVROT_TENSORS[layout])
        if not layers or keys != expected.keys() | extra or not layers.keys() <= quantizable:
            raise ValueError("ConvRot 张量名与 ImageSR transformer 不匹配。")

        for name, reference in expected.items():
            value = state.get_tensor(name)
            if name in layers:
                layer = name.removesuffix(".weight")
                quant = layers[name]
                data, layout, params = _read_convrot_weight(state, layer, value, reference.shape, quant, device)
                tensors[name] = nn.Parameter(QuantizedTensor(data, layout, params), requires_grad=False)
                if use_reference and (execution_device or device).type == "cuda":
                    backend = (
                        "triton" if quant["format"] == W4A8_FORMAT and registry.is_available("triton") else "eager"
                    )
                    linear = transformer.get_submodule(layer)
                    replacement = _ConvRotLinear(
                        linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta"
                    )
                    replacement.backend = backend
                    transformer.set_submodule(layer, replacement)
            else:
                if value.shape != reference.shape or not value.is_floating_point():
                    raise ValueError(f"{name} 应为形状匹配的浮点张量。")
                keep_fp32 = any(key in name.split(".") for key in cls._keep_in_fp32_modules)
                tensors[name] = value.to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)

    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.to(device=device).requires_grad_(False).eval()


def _read_convrot_weight(state, layer, value, shape, quant, device):
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout

    n, k = shape
    group = quant.get("convrot_groupsize", 256)
    if (
        value.dtype != torch.int8 or quant.get("convrot") is not True
        or type(group) is not int or group not in CONVROT_GROUP_SIZES or k % group
    ):
        raise ValueError(f"{layer} 的 ConvRot 权重或旋转分组无效。")

    if quant["format"] == W4A8_FORMAT:
        group_size = quant.get("group_size")
        relative = state.get_tensor(f"{layer}.weight_s_rel")
        channel = state.get_tensor(f"{layer}.weight_s_channel")
        codebook = state.get_tensor(f"{layer}.weight_codebook")
        if (
            value.shape != (n, k // 2) or type(group_size) is not int or group_size < 4
            or (16 % group_size and group_size % 16) or k % 16 or k % group_size
            or relative.shape != (n, k // group_size)
            or relative.dtype not in (torch.float8_e4m3fn, torch.float32)
            or channel.shape != (n,) or channel.dtype != torch.float32
            or codebook.shape != (16,) or codebook.dtype != torch.float32
            or not torch.isfinite(relative.float()).all()
            or not ((channel > 0) & torch.isfinite(channel)).all()
            or not torch.isfinite(codebook).all()
        ):
            raise ValueError(f"{layer} 的 W4A8 ConvRot 权重或缩放无效。")
        params = AsymW4A8Int8Layout.Params(
            scale=relative.to(device), orig_dtype=torch.bfloat16, orig_shape=tuple(shape),
            s_channel=channel.to(device), codebook=codebook.to(device),
            group_size=group_size, convrot_groupsize=group,
        )
        return value.to(device), "AsymW4A8Int8Layout", params

    scale = state.get_tensor(f"{layer}.weight_scale")
    if (
        value.shape != shape or scale.dtype != torch.float32
        or scale.shape not in ((n,), (n, 1)) or not ((scale > 0) & torch.isfinite(scale)).all()
    ):
        raise ValueError(f"{layer} 的 INT8 ConvRot 权重或缩放无效。")
    params = TensorWiseINT8Layout.Params(
        scale=scale.reshape(-1, 1).to(device), orig_dtype=torch.bfloat16,
        orig_shape=tuple(shape), convrot=True, convrot_groupsize=group,
    )
    return value.to(device), "TensorWiseINT8Layout", params


def load_quantized_pipeline(model: str, weights: str | Path, device: str | torch.device = "cuda") -> KandinskyImageSRPipeline:
    """用本地 GGUF / ConvRot / TorchAO transformer 组装 ImageSR pipeline。"""
    device = torch.device(device)
    weights = Path(weights)
    if weights.is_file() and weights.suffix.lower() == ".gguf":
        transformer = _load_gguf_transformer(model, weights, device)
    elif weights.is_file() and weights.suffix.lower() == ".safetensors":
        transformer = _load_convrot_transformer(model, weights, device)
    elif weights.is_dir():
        if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
            raise ValueError("TorchAO FP8 ImageSR 需要计算能力 8.9 以上的 NVIDIA 显卡。")
        with torch.inference_mode(False), torch.no_grad():
            transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
                weights, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
            )
        base_config = transformer.load_config(model, subfolder="transformer")
        actual = {key: transformer.config[key] for key in base_config if not key.startswith("_")}
        if gguf_config(base_config) != gguf_config(actual):
            raise ValueError("量化 transformer 配置与基础 ImageSR 模型不一致。")
    else:
        raise ValueError("weights 需指向 ImageSR 的 GGUF / ConvRot 文件或 TorchAO 目录。")
    pipeline = KandinskyImageSRPipeline.from_pretrained(model, transformer=transformer, dtype=torch.bfloat16)
    pipeline.vae.to(device)
    return pipeline
