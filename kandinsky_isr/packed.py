# -*- coding: utf-8 -*-
"""Kandinsky ImageSR 2.0 权重读取：单文件 checkpoint 与 Diffusers 目录。

自写实现，保持与官方 checkpoint 的 metadata 字段和 tensor key 契约一致。
"""

from __future__ import annotations

from functools import lru_cache
import json

LEGACY_FORMAT = "kandinsky-image-sr-2.0-single-v1"
PACKED_FORMAT = "kandinsky-image-sr-2.0-single-v2"
PACKED_FORMATS = (LEGACY_FORMAT, PACKED_FORMAT)
LEGACY_PACKED_NAME = "Kandinsky-ImageSR-2.0-single.safetensors"
PACKED_NAME = "Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors"
PIPELINE_OPTIONS = (
    "upscale_factors", "one_step_t_by_factor", "tile_size", "overlap", "text_sequence_length", "scale_factor",
)


@lru_cache(maxsize=128)
def _has_packed_marker(path, mtime, size):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            return (file.metadata() or {}).get("imagesr_format") in PACKED_FORMATS
    except (OSError, SafetensorError, ValueError):
        return False


def is_packed_checkpoint(path):
    try:
        if path.suffix.lower() != ".safetensors" or not path.is_file():
            return False
        stat = path.stat()
        return _has_packed_marker(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


def _model_config(metadata, name, expected_class):
    value = json.loads(metadata.get(name, "null"))
    if not isinstance(value, dict) or value.get("_class_name") != expected_class:
        raise ValueError(f"打包权重里的 {name} 无效；期望 {expected_class}。")
    return value


def _packed_metadata(file, path):
    metadata = file.metadata() or {}
    if metadata.get("imagesr_format") not in PACKED_FORMATS:
        raise ValueError(f"不是 ImageSR 2.0 单文件权重：{path}")
    return metadata


def read_pipeline_config(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        return _model_config(_packed_metadata(file, path), "pipeline_config", "KandinskyImageSRPipeline")


def make_pipeline(pipeline_config, transformer, vae, pipeline_cls):
    options = {key: pipeline_config[key] for key in PIPELINE_OPTIONS if key in pipeline_config}
    options.setdefault("upscale_factors", (2, 4))
    return pipeline_cls(transformer=transformer, vae=vae, **options)


def _fp8_config(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("_class_name") != "KandinskyImageSRBakedTransformer3DModel":
        raise ValueError("需要 TorchAO ImageSR transformer 的 config.json。")
    quant = config.get("quantization_config")
    recipe = quant.get("quant_type") if isinstance(quant, dict) and quant.get("quant_method") == "torchao" else None
    recipe = recipe.get("default") if isinstance(recipe, dict) else None
    if not isinstance(recipe, dict) or recipe.get("_type") != "Float8DynamicActivationFloat8WeightConfig":
        raise ValueError("需要官方 TorchAO 动态激活/权重的 FP8 导出格式。")
    return config


def is_fp8_directory(path):
    try:
        if not path.is_dir():
            return False
        _fp8_config(path)
        return True
    except (OSError, ValueError):
        return False


def _load_fp8_transformer(config, path, device):
    import torch

    from .transformer import KandinskyImageSRBakedTransformer3DModel
    from .quantization import gguf_config

    config_override = _fp8_config(path)
    comparable = {name: config_override.get(name) for name in config if not name.startswith("_")}
    if gguf_config(config) != gguf_config(comparable):
        raise ValueError("TorchAO FP8 transformer 配置与基础 ImageSR 模型不一致。")
    canonical = "diffusion_pytorch_model.safetensors"
    index = path / f"{canonical}.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        mapping = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(mapping, dict) or not mapping or not all(
            isinstance(name, str) and name.endswith(".safetensors") and not any(c in name for c in "/\\:")
            for name in mapping.values()
        ):
            raise ValueError("TorchAO FP8 权重索引无效。")
        files = set(mapping.values())
    else:
        files = {canonical}
    if not all((path / f).is_file() and (path / f).stat().st_size > 0 for f in files):
        raise ValueError("TorchAO FP8 目录缺少权重文件或文件为空。")
    if device is None or device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
        raise ValueError("TorchAO FP8 ImageSR 需要计算能力 8.9 以上的 NVIDIA 显卡。")
    try:
        import torchao  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('请用 ComfyUI 的 Python 安装 "torchao>=0.16,<0.17"。') from exc
    with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):
        out = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True, use_safetensors=True,
        )
        return out.to(device="cpu").requires_grad_(False).eval()


def load_quant_transformer(config, path, execution_device):
    import torch

    from .quantization import _load_convrot_transformer, _load_gguf_transformer

    cpu = torch.device("cpu")
    if path.is_dir():
        device = torch.device(execution_device) if execution_device is not None else None
        return _load_fp8_transformer(config, path, device)
    if path.suffix.lower() == ".gguf":
        return _load_gguf_transformer(config, path, cpu)
    if path.suffix.lower() == ".safetensors":
        return _load_convrot_transformer(config, path, cpu, execution_device=execution_device)
    raise ValueError("请选择官方 ImageSR 的 GGUF / ConvRot 文件或 TorchAO FP8 目录。")


def _load_component(file, keys, name, cls, config, dtype):
    import torch
    from accelerate import init_empty_weights

    # RoPE 的非持久 buffer 仍需在 CPU 上初始化。
    with init_empty_weights(include_buffers=False):
        model = cls.from_config(config)
    fp32_parts = set(model._keep_in_fp32_modules or ())
    state = {}
    for tensor_name in model.state_dict():
        key = f"{name}.{tensor_name}"
        if key not in keys:
            raise ValueError(f"打包权重缺少张量：{key}")
        keys.remove(key)
        tensor = file.get_tensor(key)
        if tensor.is_floating_point():
            tensor_dtype = torch.float32 if fp32_parts.intersection(tensor_name.split(".")) else dtype
            tensor = tensor.to(dtype=tensor_dtype)
        state[tensor_name] = tensor
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()


def load_packed_checkpoint(path, pipeline_cls, *, transformer_weights=None, execution_device=None):
    import torch
    from diffusers import AutoencoderKL
    from safetensors import safe_open

    from .transformer import KandinskyImageSRBakedTransformer3DModel

    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = _packed_metadata(file, path)
        config = _model_config(metadata, "pipeline_config", "KandinskyImageSRPipeline")
        transformer_config = _model_config(
            metadata, "transformer_config", "KandinskyImageSRBakedTransformer3DModel"
        )
        vae_config = _model_config(metadata, "vae_config", "AutoencoderKL")
        keys = set(file.keys())
        if transformer_weights is None:
            transformer = _load_component(
                file, keys, "transformer", KandinskyImageSRBakedTransformer3DModel, transformer_config, torch.bfloat16
            )
        else:
            keys = {key for key in keys if not key.startswith("transformer.")}
            transformer = load_quant_transformer(transformer_config, transformer_weights, execution_device)
        vae = _load_component(file, keys, "vae", AutoencoderKL, vae_config, torch.bfloat16)
        if keys:
            raise ValueError(f"权重文件里有多余张量：{sorted(keys)[:3]}")
    return make_pipeline(config, transformer, vae, pipeline_cls)
