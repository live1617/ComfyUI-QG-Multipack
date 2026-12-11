# -*- coding: utf-8 -*-
"""设备校验、pipeline 生命周期与批量推理（QG-Multipack 自写实现）。

一个 pipeline 在两次请求之间驻留 CPU；设备迁移与推理用锁串行化，避免
并发请求互相踩对方的执行设备。
"""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from threading import Lock

import torch

from .packed import load_packed_checkpoint, load_quant_transformer, make_pipeline, read_pipeline_config

MODEL_NAME = "Kandinsky-ImageSR-2.0"
MEMORY_MODES = ("low_vram", "full_gpu")
COMPILE_OPTIONS = {
    "off": (False, False, False, False),
    "vae_decoder": (False, True, False, False),
    "dit_and_vae_decoder": (False, True, False, True),
    "vae_encoder": (True, False, False, False),
    "vae_encoder_and_decoder": (True, True, False, False),
    "vae_autotune": (True, True, True, False),
    "dit_and_vae_encoder_and_decoder": (True, True, False, True),
    "dit_and_vae_autotune": (True, True, True, True),
}
COMPILE_MODES = tuple(COMPILE_OPTIONS)
ATTENTION_MODES = ("native", "auto", "flash")
CPU_MODE = "cpu"
INDEX = "diffusion_pytorch_model.safetensors.index.json"
WEIGHTS = "diffusion_pytorch_model.safetensors"
COMPONENTS = {
    "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
}


def _has_weights(path):
    return path.is_file() and path.stat().st_size > 0


def bundle_marker(folder):
    return json.loads((folder / "model_index.json").read_text(encoding="utf-8"))


def validate_bundle(folder, *, require_transformer=True):
    """在把本地目录交给 Diffusers 前先核对元数据与分片完整性。"""
    try:
        metadata = bundle_marker(folder)
        if not isinstance(metadata, dict) or metadata.get("_class_name") != "KandinskyImageSRPipeline":
            raise ValueError("model_index.json 不是 KandinskyImageSRPipeline 索引")
        for name, expected in COMPONENTS.items():
            if metadata.get(name) != expected:
                raise ValueError(f"model_index.json 未声明官方 {name} 类")
            component = folder / name
            if not _has_weights(component / "config.json"):
                raise ValueError(f"缺少 {name}/config.json")
            if name == "transformer" and not require_transformer:
                continue
            shard_index = component / INDEX
            if shard_index.is_file():
                shard_config = json.loads(shard_index.read_text(encoding="utf-8"))
                weight_map = shard_config.get("weight_map") if isinstance(shard_config, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError(f"{name}/{INDEX} 的 weight_map 无效")
                if not all(isinstance(shard, str) for shard in weight_map.values()):
                    raise ValueError(f"{name}/{INDEX} 的分片名无效")
                for shard in set(weight_map.values()):
                    if (
                        Path(shard).name != shard or ":" in shard or "\\" in shard
                        or not shard.endswith(".safetensors") or not _has_weights(component / shard)
                    ):
                        raise ValueError(f"缺失或非法的 {name} 分片：{shard!r}")
            elif not _has_weights(component / WEIGHTS):
                raise ValueError(f"缺少 {name}/{WEIGHTS}")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{folder} 的 ImageSR 2.0 权重不完整或不兼容：{exc}") from exc


def load_official_pipeline(folder, *, transformer_weights=None, execution_device=None):
    try:
        from diffusers import AutoencoderKL

        from . import KandinskyImageSRPipeline, KandinskyImageSRBakedTransformer3DModel
    except ImportError as exc:
        raise RuntimeError("ImageSR 2.0 依赖缺失或不兼容，请用 ComfyUI 的 Python 安装 requirements.txt 后重启。") from exc
    if folder.is_file():
        return load_packed_checkpoint(
            folder, KandinskyImageSRPipeline, transformer_weights=transformer_weights,
            execution_device=execution_device,
        )
    validate_bundle(folder, require_transformer=transformer_weights is None)
    config = bundle_marker(folder)
    settings = dict(dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
    if transformer_weights is None:
        transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
            str(folder / "transformer"), **settings
        )
    else:
        transformer_config = json.loads((folder / "transformer" / "config.json").read_text(encoding="utf-8"))
        transformer = load_quant_transformer(transformer_config, transformer_weights, execution_device)
    vae = AutoencoderKL.from_pretrained(str(folder / "vae"), **settings)
    return make_pipeline(config, transformer.requires_grad_(False).eval(), vae.requires_grad_(False).eval(), KandinskyImageSRPipeline)


def model_factors(folder):
    config = read_pipeline_config(folder) if folder.is_file() else bundle_marker(folder)
    return tuple(config.get("upscale_factors", (2, 4)))


def _validate_factor(factor, factors):
    if factor not in factors:
        available = ", ".join(f"x{x}" for x in factors)
        raise ValueError(f"该模型只支持 {available}；x1 请换用新版的 x1/x2/x4 权重。")


def _cuda_device(device):
    count = torch.cuda.device_count()
    if torch.version.hip is not None or device.type != "cuda" or count == 0:
        raise RuntimeError("请选择支持原生 BF16 的 NVIDIA CUDA 设备，或用独立 CLI 的 --device cpu。")
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < count:
        raise ValueError(f"CUDA 设备 {index} 不可见（共 {count} 张）。")
    device = torch.device("cuda", index)
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError(f"{device} 需要原生 BF16 支持（NVIDIA Ampere 或更新）。")
    return device


def _validate_execution(device, secondary_device, memory_mode, compile_mode, attention, transformer_weights):
    device = torch.device(device)
    if compile_mode not in COMPILE_OPTIONS or attention not in ATTENTION_MODES:
        raise ValueError("编译模式或注意力模式无效。")
    if device.type == "cpu":
        if (
            memory_mode != CPU_MODE or secondary_device is not None
            or compile_mode != "off" or attention not in ("native", "auto") or transformer_weights is not None
        ):
            raise ValueError("CPU 推理使用未量化 BF16 权重、eager SDPA，且不支持第二设备。")
        return device, None
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"显存模式无效：{memory_mode}")
    if COMPILE_OPTIONS[compile_mode][3] and memory_mode != "full_gpu":
        raise ValueError("DiT 编译要求 full_gpu；仅 VAE 编译可用 low_vram。")
    device = _cuda_device(device)
    if secondary_device is not None:
        secondary_device = _cuda_device(torch.device(secondary_device))
        if secondary_device == device:
            raise ValueError("第二张卡必须与主卡不同。")
        if memory_mode != "full_gpu":
            raise ValueError("双卡分块推理要求 full_gpu，且每张卡都要放得下一份完整模型。")
    for gpu in (device, secondary_device):
        if gpu is None:
            continue
        capability = torch.cuda.get_device_capability(gpu)
        if transformer_weights is not None and transformer_weights.is_dir() and capability < (8, 9):
            raise RuntimeError(f"TorchAO FP8 要求 {gpu} 的计算能力不低于 8.9。")
    return device, secondary_device


def _setup_compile(pipe, mode):
    if mode == "off":
        return
    if find_spec("triton") is None:
        raise RuntimeError("编译需要可用的 Triton/Inductor；选择 off 可用 eager 推理。")
    encoder, decoder, autotune, dit = COMPILE_OPTIONS[mode]
    if decoder:
        pipe.compile_vae_decoder(autotune=autotune)
    if encoder:
        pipe.compile_vae_encoder(autotune=autotune)
    if dit:
        pipe.compile_transformer_blocks()


def _setup_attention(pipe, attention, device):
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    from .attention import AttentionBackend, configure_attention

    flash2_available = find_spec("flash_attn") is not None
    if attention == "flash" and not flash2_available:
        raise RuntimeError("FlashAttention-2 需要安装兼容的 flash-attn；选择 native 使用 PyTorch SDPA。")
    if attention == "auto" and not flash2_available:
        attention = "native"

    # Diffusers 的 setter 会同时改模型 processor 和进程级默认；保留前者、还原后者。
    previous, _ = _AttentionBackendRegistry.get_active_backend()
    try:
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            selected = configure_attention(pipe.transformer, AttentionBackend(attention), device)
    finally:
        _AttentionBackendRegistry.set_active_backend(previous)
    pipe._t8_attention_backend = selected.value


class PipelineRuntime:
    """缓存一份 pipeline，空闲时驻留 CPU，设备迁移与推理串行化。"""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._pipe = None
        self._replica = None

    @staticmethod
    def _prepare(folder, device, memory_mode, weights, compile_mode, attention):
        pipe = load_official_pipeline(folder, transformer_weights=weights, execution_device=device)
        _setup_attention(pipe, attention, device)
        _setup_compile(pipe, compile_mode)
        if memory_mode == "low_vram":
            pipe.transformer.enable_group_offload(
                onload_device=device, offload_type="block_level", num_blocks_per_group=1, use_stream=False,
            )
        return pipe

    def upscale(self, folder, image, *, device, factor, creativity, memory_mode, before_image, after_image,
                transformer_weights=None, compile_mode="off", attention="native", secondary_device=None,
                one_step_t=None, cpu_compat=False):
        _validate_factor(factor, model_factors(folder))
        device, secondary_device = _validate_execution(
            device, secondary_device, memory_mode, compile_mode, attention, transformer_weights,
        )
        if cpu_compat and device.type != "cpu":
            raise ValueError("CPU 兼容模式仅可用于 CPU。")
        key = (folder, device, memory_mode, transformer_weights, compile_mode, attention, secondary_device)
        fp8 = transformer_weights is not None and transformer_weights.is_dir()
        # ComfyUI 会进入 inference_mode；TorchAO 在 offload/onload 时换参数子类，需要版本计数。
        weight_context = torch.inference_mode(False) if fp8 else nullcontext()
        with self._lock, weight_context, torch.no_grad():
            if self._key != key:
                self._pipe = self._replica = self._key = None
                pipe = self._prepare(folder, device, memory_mode, transformer_weights, compile_mode, attention)
                if secondary_device is not None:
                    self._replica = self._prepare(
                        folder, secondary_device, memory_mode, transformer_weights, compile_mode, attention,
                    )
                self._pipe, self._key = pipe, key

            pipe = self._pipe
            active = pipe.vae if memory_mode == "low_vram" else pipe
            try:
                with ExitStack() as restore:
                    if device.type != "cpu":
                        restore.callback(active.to, "cpu")
                        active.to(device)
                    if self._replica is not None:
                        restore.callback(self._replica.to, "cpu")
                        self._replica.to(secondary_device)
                    device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
                    with device_context, torch.inference_mode(not fp8 and not cpu_compat):
                        return upscale_batch(
                            pipe, image, factor, creativity, before_image, after_image,
                            secondary_pipeline=self._replica, one_step_t=one_step_t,
                        )
            except BaseException:
                # 被打断/OOM 后 group-offload 钩子可能停在调用中途，丢弃缓存重建。
                self._pipe = self._replica = self._key = None
                raise


@torch.no_grad()
def upscale_batch(pipe, image, factor, creativity, before_image, after_image, *, secondary_pipeline=None, one_step_t=None):
    batch, height, width, _ = image.shape
    out_h, out_w = height * factor, width * factor
    output = torch.empty((batch, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    for i in range(batch):
        before_image()
        source = image[i : i + 1].permute(0, 3, 1, 2).to(device="cpu", dtype=torch.float32).contiguous()
        extra = {}
        if secondary_pipeline is not None:
            extra["secondary_pipeline"] = secondary_pipeline
        if one_step_t is not None:
            extra["one_step_t"] = one_step_t
        result = pipe(source, upscale_factor=factor, creativity=creativity, tile_batch_size=1, output_type="pt", **extra)
        pixels = result.images
        if not isinstance(pixels, torch.Tensor) or pixels.shape != (1, 3, out_h, out_w):
            raise RuntimeError(f"官方 pipeline 返回了异常的图像形状：{getattr(pixels, 'shape', None)}")
        output[i : i + 1].copy_(pixels.permute(0, 2, 3, 1))
        after_image()
    return output
