# -*- coding: utf-8 -*-
"""QG_LightImageSR —— Kandinsky ImageSR 2.0 的轻量等价替代。

接口沿用 Kandinsky ImageSR 2.0 的口径：一张图、一个模型、x1/x2/x4 倍率、
creativity 0~8、low_vram/full_gpu 显存模式，输出一张同尺寸按倍率放大的图。

算法与上游完全独立：**不加载 8.1 GB 的 DiT/FLUX 单体，不搬任何第三方节点源码**。
底层改用 ComfyUI 自带的判别式超分能力（spandrel 模型 + comfy.utils.tiled_scale），
因此 GTX 1650 这类 Turing 卡也能跑。

口径差异（有意为之，用户已确认）：
* x1 = 原尺寸增强：模型放大后降采样回原尺寸，再做 creativity 混合。
* creativity = 细节强度：0 为纯插值（保真），8 为纯模型输出（细节最强），
  上游的 timestep 语义在这里没有对应物，只能等价到「偏离原图的程度」。
* model = upscale_models 目录里的现成小模型（ESRGAN / RealESRGAN / OmniSR 等），
  不是 diffusion_models 下 8.1 GB 的 Kandinsky 专用权重。

无实例状态：V3 节点被 lock_class 锁住 __setattr__，模型缓存放模块级。
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from comfy_api.latest import io

_NO_MODEL = "<none>"
_FACTORS = ("x4", "x2", "x1")
_MEMORY_MODES = ("low_vram", "full_gpu")
_CACHE_LIMIT = 3

# 模块级模型缓存：key 含路径 + 文件指纹，避免同名替换权重后仍用旧模型。
MODEL_CACHE = {}


def _candidate_roots():
    """upscale_models 的候选根目录，含 extra_model_paths 挂载与本包统一兜底。"""
    from .qg_model_paths import category_roots
    return category_roots("upscale_models")


def model_names():
    """列出 ComfyUI upscale_models 下的模型；无模型时给一个占位选项。

    ComfyUI 启动时会加载 extra_model_paths.yaml，但单文件测试环境不会；
    这里同时扫本包统一路径层，保证两种环境都能看到同一批模型。
    """
    names = set()
    try:
        import folder_paths
        names.update(folder_paths.get_filename_list("upscale_models"))
    except Exception:
        pass
    for root in _candidate_roots():
        try:
            for entry in os.scandir(root):
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in (
                        ".pth", ".pt", ".ckpt", ".safetensors", ".bin"):
                    names.add(entry.name)
        except OSError:
            continue
    ordered = sorted(names)
    return ordered if ordered else [_NO_MODEL]


def _model_key(name):
    """返回 (绝对路径, 缓存键)；文件不存在抛中文错误。"""
    if not isinstance(name, str) or not name or name == _NO_MODEL:
        raise ValueError("请先在 upscale_models 目录放入超分模型（ESRGAN / RealESRGAN / OmniSR 等）。")
    path = None
    try:
        import folder_paths
        path = folder_paths.get_full_path("upscale_models", name)
    except Exception:
        pass
    if not path:
        for root in _candidate_roots():
            candidate = os.path.join(root, name)
            if os.path.isfile(candidate):
                path = candidate
                break
    if not path or not os.path.isfile(path):
        raise ValueError("找不到超分模型 %r，请确认它在 ComfyUI/models/upscale_models 下。" % name)
    stat = os.stat(path)
    return path, (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)


def load_model(name):
    """加载 spandrel 描述器并缓存；只调用框架 API，不复制其实现。"""
    from spandrel import ModelLoader

    path, key = _model_key(name)
    cached = MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    import comfy.utils

    state = comfy.utils.load_torch_file(path, safe_load=True)
    # 一些第三方权重把整网包在 module. 前缀下；统一去掉，属于权重格式兼容。
    if any(str(k).startswith("module.") for k in state):
        state = {str(k)[7:] if str(k).startswith("module.") else k: v
                 for k, v in state.items()}
    descriptor = ModelLoader().load_from_state_dict(state).eval()
    scale = float(getattr(descriptor, "scale", 0) or 0)
    if scale <= 0:
        raise ValueError("模型 %r 不是单图超分模型（spandrel 未报告有效倍率）。" % name)

    if len(MODEL_CACHE) >= _CACHE_LIMIT:
        oldest = next(iter(MODEL_CACHE))
        MODEL_CACHE.pop(oldest, None)
    MODEL_CACHE[key] = descriptor
    return descriptor


def _interpolate(tensor, size):
    """双三次缩放；不依赖 ComfyUI 的 common_upscale，便于独立测试。"""
    return F.interpolate(tensor, size=(int(size[0]), int(size[1])),
                         mode="bicubic", align_corners=False)


def _invoke_model(descriptor, rgb, tile, device):
    """分块调用超分模型；rgb 是 [1,3,H,W] 浮点张量。"""
    import comfy.utils

    overlap = max(8, tile // 8)
    steps = comfy.utils.get_tiled_scale_steps(
        rgb.shape[3], rgb.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
    progress = comfy.utils.ProgressBar(steps)
    return comfy.utils.tiled_scale(
        rgb, lambda chunk: descriptor(chunk.float()),
        tile_x=tile, tile_y=tile, overlap=overlap,
        upscale_amount=descriptor.scale, pbar=progress, output_device=device)


def _enhance_rgb(rgb, descriptor, factor, alpha, tile, device):
    """单帧 RGB [1,3,H,W] → 指定倍率 [1,3,H*f,W*f]。"""
    height, width = int(rgb.shape[2]), int(rgb.shape[3])
    target = (height * factor, width * factor)

    # 插值基线：creativity=0 时完整保留原图信息，不做任何模型增强。
    baseline = _interpolate(rgb, target) if factor != 1 else rgb
    if alpha <= 0.0:
        return baseline

    scale = float(descriptor.scale)
    enhanced = rgb
    # 模型倍率不足时多跑一次，仍不足则交给插值补齐；这是独立实现的换算策略。
    for _ in range(4):
        if scale >= factor or enhanced.shape[2] >= target[0] and enhanced.shape[3] >= target[1]:
            break
        enhanced = _invoke_model(descriptor, enhanced, tile, device)
        scale *= float(descriptor.scale)
        if scale >= factor:
            break
    else:
        pass
    if enhanced is rgb:
        enhanced = _invoke_model(descriptor, enhanced, tile, device)

    if enhanced.shape[2:] != torch.Size(target):
        enhanced = _interpolate(enhanced, target)
    enhanced = enhanced.clamp(0.0, 1.0)
    return baseline + (enhanced - baseline) * alpha


class QGLightImageSR(io.ComfyNode):
    CATEGORY = "QG 工具"

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_LightImageSR",
            display_name="QG 轻量超分",
            category=cls.CATEGORY,
            description="Kandinsky ImageSR 2.0 的轻量等价替代：用现成超分模型做 x1 原尺寸增强与 x2/x4 放大。",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=model_names(),
                    tooltip="ComfyUI/models/upscale_models 下的模型，如 ESRGAN_4x / RealESRGAN_x2plus。"),
                io.Combo.Input("upscale_factor", options=list(_FACTORS), default="x4",
                    tooltip="x1 原尺寸增强，x2/x4 放大。"),
                io.Int.Input("creativity", default=4, min=0, max=8, step=1,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="细节强度：0 纯插值最保真，8 纯模型细节最强，默认 4 均衡。"),
                io.Combo.Input("memory_mode", options=list(_MEMORY_MODES), default="low_vram",
                    tooltip="low_vram 用小分块并及时释放显存；full_gpu 用大分块、模型留显存。"),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, image, model, upscale_factor, creativity, memory_mode):
        return io.NodeOutput(*cls().upscale(
            image, model, upscale_factor, creativity, memory_mode))

    def upscale(self, image, model, upscale_factor, creativity, memory_mode):
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] not in (3, 4):
            raise ValueError("需要 ComfyUI IMAGE 张量 [B,H,W,3] 或 [B,H,W,4]。")
        if int(image.shape[0]) == 0:
            return (torch.empty((0, int(image.shape[1]), int(image.shape[2]), int(image.shape[3])),
                                dtype=torch.float32),)
        if upscale_factor not in _FACTORS or memory_mode not in _MEMORY_MODES:
            raise ValueError("倍率或显存模式不在候选项内。")
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError("creativity 必须是 0~8 的整数。")

        import comfy.model_management as mm

        factor = int(upscale_factor[1:])
        alpha = float(creativity) / 8.0
        tile = 256 if memory_mode == "low_vram" else 512
        device = torch.device(mm.get_torch_device())
        descriptor = load_model(model)
        # spandrel 描述器要显式搬到执行设备；low_vram 跑完再搬回 CPU。
        try:
            descriptor.model.to(device)
        except Exception as exc:
            raise RuntimeError("超分模型无法移动到执行设备 %s：%s" % (device, exc)) from exc

        frames = []
        source = image.float()
        for index in range(int(source.shape[0])):
            frame = source[index:index + 1].permute(0, 3, 1, 2).contiguous()  # [1,C,H,W]
            has_alpha = frame.shape[1] == 4
            rgb, channel = frame[:, :3], frame[:, 3:4] if has_alpha else None
            try:
                enhanced = _enhance_rgb(rgb.to(device), descriptor, factor, alpha, tile, device)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    "超分显存不足。请改用 low_vram、缩小输入尺寸，或关闭其他占显存的节点。") from exc
            if channel is not None:
                size = (int(enhanced.shape[2]), int(enhanced.shape[3]))
                alpha_out = _interpolate(channel.to(enhanced.device), size)
                enhanced = torch.cat([enhanced, alpha_out], dim=1)
            frames.append(enhanced.detach().cpu().permute(0, 2, 3, 1)[0])

        if memory_mode == "low_vram" and device.type == "cuda":
            try:
                descriptor.model.to("cpu")
            except Exception:
                pass
            torch.cuda.empty_cache()

        result = torch.stack(frames, dim=0).clamp(0.0, 1.0)
        print("[Light ImageSR] %d 帧 | %s x%d | creativity %d (alpha %.2f) | %s | %s"
              % (len(frames), model, factor, creativity, alpha, memory_mode, upscale_factor))
        return (result,)


NODE_CLASS_MAPPINGS = {"QG_LightImageSR": QGLightImageSR}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_LightImageSR": "QG 轻量超分"}
