# -*- coding: utf-8 -*-
"""QG_KandinskyImageSR —— 官方 Kandinsky ImageSR 2.0 生成式超分节点。

与 QG_LightImageSR（spandrel 判别式轻量超分）的区别：本节点加载官方 8.1GB
DiT + FLUX VAE 权重，走原版单步 flow 生成式管线，可加载官方 GGUF/ConvRot/
FP8 量化权重；需要 NVIDIA Ampere（计算能力 ≥8.0）+ 原生 BF16。

后端全部在 kandinsky_isr/ 子包内自写，state_dict 与官方 757 key 逐项对齐。
依赖缺失时本模块导入失败，由 __init__.py 的 try/except 兜住，其余节点照常。
"""

from __future__ import annotations

from pathlib import Path

import torch

from comfy_api.latest import io

MODEL_NAME = "Kandinsky-ImageSR-2.0"
NO_OVERRIDE = "none"
QUANT_DIR = "Kandinsky-ImageSR-2.0-quantized"
_FACTORS = ("x4", "x2", "x1")
_MEMORY_MODES = ("low_vram", "full_gpu")
_COMPILE_MODES = (
    "off", "vae_decoder", "dit_and_vae_decoder", "vae_encoder",
    "vae_encoder_and_decoder", "vae_autotune",
    "dit_and_vae_encoder_and_decoder", "dit_and_vae_autotune",
)
_ATTENTION_MODES = ("native", "auto", "flash")

# 模块级单例：V3 节点被 lock_class 锁住 __setattr__，运行时状态不能挂实例。
_RUNTIME = None


def _backend():
    from . import kandinsky_isr as backend

    return backend


def _model_roots():
    import folder_paths

    return [Path(p) for p in folder_paths.get_folder_paths("diffusion_models")]


def model_names():
    """列出 diffusion_models 下的官方 bundle 目录与单文件权重。"""
    names = {MODEL_NAME}
    try:
        backend = _backend()
        packed = __import__(backend.__name__ + ".packed", fromlist=["is_packed_checkpoint"])
        runtime = __import__(backend.__name__ + ".runtime", fromlist=["bundle_marker"])
    except Exception:
        packed = runtime = None
    for root in _model_roots():
        if not root.is_dir():
            continue
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for folder in entries:
            if not folder.is_dir():
                if packed is not None and packed.is_packed_checkpoint(folder):
                    names.add(folder.name)
                continue
            try:
                metadata = runtime.bundle_marker(folder) if runtime is not None else None
            except (OSError, ValueError):
                continue
            if isinstance(metadata, dict) and metadata.get("_class_name") == "KandinskyImageSRPipeline":
                names.add(folder.name)
    priority = [name for name in (MODEL_NAME,) if name in names]
    packed_names = sorted(n for n in names if n.startswith("Kandinsky-ImageSR-2.0") and n.endswith(".safetensors"))
    return [*priority, *packed_names, *sorted(names - set(priority) - set(packed_names))]


def quant_model_paths():
    """diffusion_models/Kandinsky-ImageSR-2.0-quantized 下的量化权重文件名。"""
    models = {}
    try:
        backend = _backend()
        packed = __import__(backend.__name__ + ".packed", fromlist=["is_fp8_directory"])
    except Exception:
        return models
    for root in _model_roots():
        subdir = root / QUANT_DIR
        if not subdir.is_dir():
            continue
        try:
            entries = list(subdir.iterdir())
        except OSError:
            continue
        for file in entries:
            if (file.is_file() and file.suffix.lower() in (".gguf", ".safetensors")) or packed.is_fp8_directory(file):
                models.setdefault(file.name, file.resolve())
    return models


def secondary_devices():
    if torch.version.hip is not None:
        return [NO_OVERRIDE]
    try:
        count = torch.cuda.device_count()
    except Exception:
        count = 0
    return [NO_OVERRIDE, *(f"cuda:{index}" for index in range(count))]


def _resolve_bundle(name):
    backend = _backend()
    packed = __import__(backend.__name__ + ".packed", fromlist=["is_packed_checkpoint"])
    runtime = __import__(backend.__name__ + ".runtime", fromlist=["bundle_marker"])
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in "/\\:"):
        raise ValueError("请选择模型列表里的 ImageSR bundle 目录或单文件权重。")
    roots = _model_roots()
    folders = [root / name for root in roots]
    for folder in folders:
        if (folder / "model_index.json").is_file():
            return folder.resolve()
        if packed.is_packed_checkpoint(folder):
            return folder.resolve()
    for folder in folders:
        if folder.is_dir():
            return folder.resolve()
    raise FileNotFoundError(
        f"在 ComfyUI 的 diffusion_models 目录里找不到 ImageSR 2.0 模型 {name!r}："
        f"{', '.join(map(str, roots))}。请按官方说明下载 8.1GB 权重。"
    )


def _runtime():
    global _RUNTIME
    if _RUNTIME is None:
        backend = _backend()
        runtime = __import__(backend.__name__ + ".runtime", fromlist=["PipelineRuntime"])
        _RUNTIME = runtime.PipelineRuntime()
    return _RUNTIME


class QGKandinskyImageSR(io.ComfyNode):
    CATEGORY = "QG 工具"

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_KandinskyImageSR",
            display_name="QG Kandinsky 超分",
            category=cls.CATEGORY,
            description="官方 Kandinsky ImageSR 2.0 生成式超分：x1 原尺寸增强 / x2 / x4 放大，支持官方量化权重；需 Ampere 及以上显卡。",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=model_names(),
                    tooltip="diffusion_models 下的官方 ImageSR bundle 目录或单文件权重（约 8.1GB）。"),
                io.Combo.Input("upscale_factor", options=list(_FACTORS), default="x4",
                    tooltip="x1 原尺寸增强，x2/x4 放大。"),
                io.Int.Input("creativity", default=4, min=0, max=8, step=1,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="官方校准档位 0~8，4 为默认值；越大细节越强、越偏离原图。"),
                io.Combo.Input("memory_mode", options=list(_MEMORY_MODES), default="low_vram",
                    tooltip="low_vram 逐 block 换入换出；full_gpu 常驻显存，速度更快。"),
                io.Combo.Input("transformer_weights", options=[NO_OVERRIDE, *sorted(quant_model_paths())],
                    default=NO_OVERRIDE,
                    tooltip="可选：官方 GGUF / ConvRot / TorchAO FP8 transformer，放在 diffusion_models/Kandinsky-ImageSR-2.0-quantized。"),
                io.Combo.Input("compile_mode", options=list(_COMPILE_MODES), default="off",
                    tooltip="可选 Inductor 编译；DiT 编译要求 full_gpu，需可用的 Triton。"),
                io.Combo.Input("attention", options=list(_ATTENTION_MODES), default="native",
                    tooltip="native 用 PyTorch SDPA；flash 需安装 flash-attn。"),
                io.Combo.Input("secondary_device", options=secondary_devices(), default=NO_OVERRIDE,
                    tooltip="可选第二张 CUDA 卡并行分块；要求 full_gpu 且两卡各放一份完整模型。"),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, image, model, upscale_factor, creativity, memory_mode,
                transformer_weights=NO_OVERRIDE, compile_mode="off",
                attention="native", secondary_device=NO_OVERRIDE):
        return io.NodeOutput(*cls().upscale(
            image, model, upscale_factor, creativity, memory_mode,
            transformer_weights, compile_mode, attention, secondary_device))

    def upscale(self, image, model, upscale_factor, creativity, memory_mode,
                transformer_weights=NO_OVERRIDE, compile_mode="off",
                attention="native", secondary_device=NO_OVERRIDE):
        import comfy.model_management as mm

        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError("需要 ComfyUI IMAGE 张量 [B,H,W,3]。")
        if int(image.shape[0]) == 0:
            return (torch.empty((0, int(image.shape[1]), int(image.shape[2]), 3), dtype=torch.float32),)
        if upscale_factor not in _FACTORS or memory_mode not in _MEMORY_MODES:
            raise ValueError("倍率或显存模式不在候选项内。")
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError("creativity 必须是 0~8 的整数。")

        folder = _resolve_bundle(model)
        quant = None
        if transformer_weights != NO_OVERRIDE:
            quant = quant_model_paths().get(transformer_weights)
            if quant is None:
                raise FileNotFoundError(
                    f"量化权重 {transformer_weights!r} 不在 diffusion_models/{QUANT_DIR} 下。")
        secondary = None if secondary_device == NO_OVERRIDE else secondary_device

        runtime = _runtime()
        result = runtime.upscale(
            folder, image,
            device=torch.device(mm.get_torch_device()),
            factor=int(upscale_factor[1:]),
            creativity=creativity,
            memory_mode=memory_mode,
            before_image=mm.throw_exception_if_processing_interrupted,
            after_image=lambda: None,
            transformer_weights=quant,
            compile_mode=compile_mode,
            attention=attention,
            secondary_device=secondary,
        )
        return (result,)


NODE_CLASS_MAPPINGS = {"QG_KandinskyImageSR": QGKandinskyImageSR}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_KandinskyImageSR": "QG Kandinsky 超分"}
