"""QG BEN3 抠图 —— BEN3 背景移除节点（本包 V1 风格适配）。

来源：用户自己的插件 ComfyUI-BEN3-V3 v1.0.0（2026-12-03，资料库 zip），
其中 nodes.py 是 ComfyUI V3 `io.ComfyNode` 实现，ben3_runtime.py 是推理
运行时。本包统一用 V1 `NODE_CLASS_MAPPINGS` 注册，ComfyUI 对同一插件目录
只会走 V1 分支（有 NODE_CLASS_MAPPINGS 时不再调用 comfy_entrypoint），
所以这里把两个节点的 schema 翻译成 V1 写法；算法与权重解析逻辑沿用
ben3_runtime.py 与从原 nodes.py 搬来的模型发现/缓存代码。

节点 ID 从 BEN3V3RemoveBackground / BEN3V3UnloadModels 改为
QG_BEN3RemoveBackground / QG_BEN3UnloadModels（本包所有节点统一 QG_ 前缀）。
原插件工作流需重连这两个节点，其余参数名与默认值保持一致。

运行时另按本包约定补了两处防护：遮罩 nan_to_num（半精度下 NaN 不能靠
clamp 拦住）、空批次 [0,H,W] 直通（不能 torch.cat 空列表）。
"""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

import folder_paths
import comfy.model_management as model_management

from comfy_api.latest import io

try:  # 包内相对导入优先；顶层导入留给单文件测试
    from . import ben3_runtime as _runtime
except ImportError:  # pragma: no cover
    import ben3_runtime as _runtime

BEN3Runner = _runtime.BEN3Runner


# ---------------------------------------------------------------------------
# 模型来源：本地文件 + 可自动下载的 Hugging Face 预设
# ---------------------------------------------------------------------------
class RemoteModelSpec:
    """一个 auto: 下载预设。"""

    __slots__ = ("label", "repo_id", "filename")

    def __init__(self, label: str, repo_id: str, filename: str):
        self.label = label
        self.repo_id = repo_id
        self.filename = filename


REMOTE_MODEL_SPECS: Dict[str, RemoteModelSpec] = {
    "auto: PramaLLC/BEN3 (ben3.pth)": RemoteModelSpec(
        "auto: PramaLLC/BEN3 (ben3.pth)", "PramaLLC/BEN3", "ben3.pth"),
    "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3.safetensors)": RemoteModelSpec(
        "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3.safetensors)",
        "StudioYebisu-ship-it/BEN3-safetensors-ComfyUI", "ben3.safetensors"),
    "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3_fp16.safetensors)": RemoteModelSpec(
        "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3_fp16.safetensors)",
        "StudioYebisu-ship-it/BEN3-safetensors-ComfyUI", "ben3_fp16.safetensors"),
}

# 外部挂载（extra_model_paths.yaml）里的 BEN3 权重扫描结果：文件名 -> 绝对路径
_EXTERNAL_WEIGHTS: Dict[str, str] = {}
_EXTERNAL_SCAN_DONE = False
_MODEL_EXTENSIONS = {".pth", ".pt", ".ckpt", ".safetensors", ".bin"}


def _scan_external_ben3_weights() -> None:
    """扫描 ComfyUI 所有已注册模型目录，找出文件名含 ben3 的权重。"""
    global _EXTERNAL_SCAN_DONE
    if _EXTERNAL_SCAN_DONE:
        return
    _EXTERNAL_SCAN_DONE = True
    for folder_name in list(folder_paths.folder_names_and_paths.keys()):
        try:
            names = folder_paths.get_filename_list(folder_name)
        except Exception:
            continue
        for name in names:
            if Path(name).suffix.lower() not in _MODEL_EXTENSIONS:
                continue
            if "ben3" not in Path(name).stem.lower():
                continue
            try:
                full = folder_paths.get_full_path(folder_name, name)
            except Exception:
                full = None
            if full and Path(full).is_file():
                _EXTERNAL_WEIGHTS.setdefault(name, str(full))


# 模型缓存：V1 的 execute 是实例方法，但同一节点可能被多个实例共用，
# 仍把模型放在模块级。key 不含 image_size（改分辨率不用重载权重）。
_CACHE_KEY = Tuple[str, str, int]
_MODEL_CACHE: "OrderedDict[_CACHE_KEY, BEN3Runner]" = OrderedDict()


def _max_cached_models() -> int:
    """最多驻留几个模型实例，可用环境变量调整。"""
    try:
        return max(1, int(os.environ.get("BEN3_MAX_CACHED_MODELS", "2")))
    except (TypeError, ValueError):
        return 2


def _empty_cache() -> None:
    """释放设备缓存，统一走 ComfyUI 的管理器。"""
    if model_management is not None:
        model_management.soft_empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evict_cache(active_key: _CACHE_KEY) -> None:
    """淘汰最久未用的实例（当前正在用的永不淘汰）。"""
    while len(_MODEL_CACHE) > _max_cached_models():
        victim = next((k for k in _MODEL_CACHE if k != active_key), None)
        if victim is None:
            break
        runner = _MODEL_CACHE.pop(victim)
        try:
            runner.to(torch.device("cpu"))
        except Exception:
            pass
    _empty_cache()


def _unload_all_models() -> None:
    """彻底释放全部 BEN3 模型：移回 CPU、清空缓存字典、清显存缓存。

    供主节点「保留模型显存=False」与独立释放节点共用，保证两个入口
    行为完全一致——关掉开关即等价于执行一次「QG BEN3 释放显存」节点。
    单个 runner 卸载失败不影响其余实例与缓存清理。
    """
    for runner in list(_MODEL_CACHE.values()):
        try:
            runner.to(torch.device("cpu"))
        except Exception:
            pass
    _MODEL_CACHE.clear()
    _empty_cache()


_BACKGROUND_CHOICES = ["transparent", "black", "white", "green", "custom"]
_PRECISION_CHOICES = ["auto", "fp16", "bf16", "fp32"]


def _ensure_background_removal_folder() -> None:
    """用标准 API 合并外部挂载路径，不覆盖 extra_model_paths 的目录。"""
    target = Path(folder_paths.models_dir) / "background_removal"
    target.mkdir(parents=True, exist_ok=True)
    add_path = getattr(folder_paths, "add_model_folder_path", None)
    if callable(add_path):
        try:
            add_path("background_removal", str(target), is_default=True)
        except TypeError:
            add_path("background_removal", str(target))
    elif "background_removal" not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths["background_removal"] = (
            [str(target)], folder_paths.supported_pt_extensions,
        )
    _scan_external_ben3_weights()


def _get_background_removal_dir() -> Path:
    """返回权重存放目录（默认 models/background_removal）。"""
    _ensure_background_removal_folder()
    paths = folder_paths.get_folder_paths("background_removal")
    if paths:
        target = Path(paths[0])
        target.mkdir(parents=True, exist_ok=True)
        return target
    base = Path(folder_paths.models_dir) / "background_removal"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _list_available_models() -> List[str]:
    """本地权重 + 外部挂载权重 + 可下载预设。"""
    _ensure_background_removal_folder()
    try:
        local_files = sorted(folder_paths.get_filename_list("background_removal"))
    except Exception:
        local_files = []
    for name in sorted(_EXTERNAL_WEIGHTS):
        if name not in local_files:
            local_files.append(name)
    return local_files + [k for k in REMOTE_MODEL_SPECS if k not in local_files]


def _resolve_model_path(model_name: str) -> Path:
    """把下拉选项解析为本地权重路径；预设不存在时自动从 HuggingFace 下载。"""
    if model_name in REMOTE_MODEL_SPECS:
        spec = REMOTE_MODEL_SPECS[model_name]
        dest_dir = _get_background_removal_dir()
        local_target = dest_dir / spec.filename
        if local_target.is_file():
            return local_target
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=spec.repo_id, filename=spec.filename, local_dir=str(dest_dir))
        return Path(downloaded)

    resolved = folder_paths.get_full_path("background_removal", model_name)
    if resolved is not None and Path(resolved).is_file():
        return Path(resolved)
    external = _EXTERNAL_WEIGHTS.get(model_name)
    if external and Path(external).is_file():
        return Path(external)
    direct = _get_background_removal_dir() / model_name
    if direct.is_file():
        return direct
    raise FileNotFoundError(
        f"找不到 BEN3 模型 {model_name!r}，请放到 "
        f"{_get_background_removal_dir()} 或在节点上选择 auto: 预设自动下载。")


def _get_target_device() -> torch.device:
    """优先用 ComfyUI 管理的设备（遵循 --cpu 等启动参数）。"""
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_runner(model_name: str, precision: str, image_size: int,
                target_device: torch.device) -> BEN3Runner:
    """解析权重路径并按 LRU 缓存加载/复用 runner。"""
    model_path = _resolve_model_path(model_name)
    mtime_ns = model_path.stat().st_mtime_ns
    cache_key = (str(model_path.resolve()), precision, mtime_ns)
    runner = _MODEL_CACHE.get(cache_key)
    if runner is None:
        runner = BEN3Runner(
            checkpoint_path=model_path, precision=precision,
            image_size=int(image_size), device=target_device)
        _MODEL_CACHE[cache_key] = runner
    else:
        runner.image_size = int(image_size)
        runner.to(target_device)
    _MODEL_CACHE.move_to_end(cache_key)
    _evict_cache(cache_key)
    return runner


# ---------------------------------------------------------------------------
# 节点 1：BEN3 Remove Background
# ---------------------------------------------------------------------------
class QGBEN3RemoveBackground(io.ComfyNode):
    """一体化节点：加载/复用 BEN3 权重并对 IMAGE 去背景。"""

    CATEGORY = "QG 工具"
    SEARCH_ALIASES = [
        "BEN3", "background removal", "去背景", "抠图", "alpha", "mask", "model loader",
    ]
    DESCRIPTION = (
        "All-in-one BEN3 background removal. transparent outputs a 4-channel RGBA "
        "image; other backgrounds output 3-channel RGB. Also returns an 8-bit "
        "alpha MASK (white = foreground). Weights can be downloaded automatically."
    )
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_BEN3RemoveBackground",
            display_name="QG BEN3 抠图",
            category=cls.CATEGORY,
            description=cls.DESCRIPTION,
            search_aliases=cls.SEARCH_ALIASES,
            inputs=[
                io.Image.Input("images", tooltip=
                    "要抠图的图像，支持单张或批量 [B,H,W,3|4]；视频帧可作为批次输入。"),
                io.Combo.Input("model_name", options=list(_list_available_models()),
                    default=next(iter(REMOTE_MODEL_SPECS)), tooltip=
                    "本地权重或 auto: 自动下载预设。外部挂载目录里名字含 ben3 的权重也会列出。"),
                io.Combo.Input("precision", options=list(_PRECISION_CHOICES),
                    default="auto", tooltip=
                    "auto 在 CUDA 上用 fp16；CPU 始终 fp32；bf16 不支持时回退 fp16。"),
                io.Int.Input("image_size", default=1024, min=256, max=2048, step=16, tooltip=
                    "模型推理分辨率（正方形，16 的倍数）。切换分辨率不重载权重。"),
                io.Int.Input("batch_size", default=4, min=1, max=64, step=1, tooltip=
                    "每次前向处理的帧数；显存不足时调小。"),
                io.Combo.Input("background", options=list(_BACKGROUND_CHOICES),
                    default="transparent", tooltip=
                    "transparent 输出 RGBA；black/white/green/custom 输出合成到纯色的 RGB。"),
                io.String.Input("custom_color_hex", default="#00FF00", tooltip=
                    "background=custom 时生效，如 #00FF00。"),
                io.Boolean.Input("invert_mask", default=False, tooltip=
                    "反转 MASK 与 alpha。"),
                io.Boolean.Input("keep_model_loaded", default=True, tooltip=
                    "关掉后清空全部 BEN3 模型缓存并释放显存，与独立的「QG BEN3 释放显存」节点效果相同；连续跑多张时开着更快。"),
            ],
            outputs=[
                io.Image.Output("image"),
                io.Mask.Output("mask"),
            ],
        )

    @classmethod
    def execute(cls, images, model_name=None, precision="auto", image_size=1024,
                batch_size=4, background="transparent", custom_color_hex="#00FF00",
                invert_mask=False, keep_model_loaded=True):
        return io.NodeOutput(*cls().run(
            images, model_name, precision, image_size, batch_size, background,
            custom_color_hex, invert_mask, keep_model_loaded))

    def run(self, images, model_name=None, precision="auto", image_size=1024,
            batch_size=4, background="transparent", custom_color_hex="#00FF00",
            invert_mask=False, keep_model_loaded=True):
        if not model_name:
            model_name = next(iter(REMOTE_MODEL_SPECS))
        target_device = _get_target_device()
        runner = _get_runner(model_name, precision, image_size, target_device)

        def check_interrupt(_start, _total):
            if model_management is not None:
                model_management.throw_exception_if_processing_interrupted()

        try:
            output_images, masks = runner.remove_background(
                images_bhwc=images, batch_size=int(batch_size),
                background=background, custom_color_hex=custom_color_hex,
                invert_mask=bool(invert_mask), on_chunk_start=check_interrupt,
            )
        finally:
            if not keep_model_loaded:
                _unload_all_models()
        return (output_images, masks)


# ---------------------------------------------------------------------------
# 节点 2：BEN3 Unload Models
# ---------------------------------------------------------------------------
class QGBEN3UnloadModels(io.ComfyNode):
    """手动清空模型缓存、释放显存。"""

    CATEGORY = "QG 工具"
    SEARCH_ALIASES = ["BEN3", "unload", "释放显存", "清理缓存"]
    DESCRIPTION = "Unload all cached BEN3 models and free GPU memory."
    OUTPUT_NODE = True

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_BEN3UnloadModels",
            display_name="QG BEN3 释放显存",
            category=cls.CATEGORY,
            description=cls.DESCRIPTION,
            search_aliases=cls.SEARCH_ALIASES,
            inputs=[io.Image.Input("images", optional=True, tooltip=
                "可选：接上游 IMAGE 保证本节点在去背景之后执行；不影响输出。")],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images=None):
        return io.NodeOutput(*cls().run(images))

    def run(self, images=None):
        _unload_all_models()
        return ()


NODE_CLASS_MAPPINGS = {
    "QG_BEN3RemoveBackground": QGBEN3RemoveBackground,
    "QG_BEN3UnloadModels": QGBEN3UnloadModels,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QG_BEN3RemoveBackground": "QG BEN3 抠图",
    "QG_BEN3UnloadModels": "QG BEN3 释放显存",
}
