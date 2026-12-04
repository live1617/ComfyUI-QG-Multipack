# QG Qwen Image 2.1 提示词优化 —— 节点本体 + llama-cpp 依赖检测/手动安装指引。
#
# 本文件是 Goohaitools-comfyui（GPL-3.0）「nodes/Qwen image 2.1 提示词优化.py」
# 的逐行移植：三种模式（文生图 / 图生图 / 反推）的判定、system prompt 选择、
# 语言锁与种子处理直接决定喂给本地 LLM 的内容，逐行移植保证与原版可互换。
# 两项目同为 GPL-3.0；不重发行参考源文件，移植写入本包并在
# THIRD-PARTY-NOTICES.md 署名。有意差异：注册 key 与 HTTP 路由前缀改为
# qg（/qg_qwen_prompt_optimizer/*，避免与参考插件冲突）、分类「QG 工具」、
# 控制台提示前缀、路由注册加 PromptServer 空指针保护（单测/无服务环境不炸）。
#
# 有意差异（Comfy Registry 合规）：上游的「点击自动安装 llama-cpp」通过在节点
# 进程内 subprocess 调 pip install 实现，违反 Registry 安全标准
# 「Runtime package installation through subprocess calls is not permitted」。
# 本包保留依赖检测与状态接口，但把自动安装改为「手动安装指引」：返回匹配当前
# 环境的 wheel 名称与发布页地址，由用户自行安装。检测函数
# _version_tuple / _llama_install_target / _llama_dependency_status 保持逐行一致。
from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import re
import sys
from pathlib import Path

import folder_paths
from aiohttp import web
from comfy_api.latest import io  # V3 节点形态；V1 兼容视图由基类提供
from server import PromptServer

from .qwen_prompt_optimizer_runtime import (
    I2I_SYSTEM_PROMPT,
    REVERSE_SYSTEM_PROMPT,
    T2I_SYSTEM_PROMPT,
    QwenImageRuntime,
    append_transparency,
    collect_images,
    prompt_text_from_result,
    json_text_from_result,
    reverse_prompt_instruction,
    rewrite_user_prompt_for_transparency,
    _rewrite_language_rules,
)


def _ensure_llm_folder_registry() -> None:
    """Match llama-cpp's LLM registry, while remaining usable without that node."""
    registry = getattr(folder_paths, "folder_names_and_paths", {})
    if "LLM" not in registry:
        roots = [
            str(Path(folder_paths.models_dir) / "LLM"),
            str(Path(folder_paths.models_dir) / "llm"),
        ]
        folder_paths.folder_names_and_paths["LLM"] = (roots, {".gguf"})
    else:
        roots, extensions = registry["LLM"]
        roots = list(roots)
        extensions = set(extensions)
        for root in (
            str(Path(folder_paths.models_dir) / "LLM"),
            str(Path(folder_paths.models_dir) / "llm"),
        ):
            if root not in roots:
                roots.append(root)
        extensions.add(".gguf")
        folder_paths.folder_names_and_paths["LLM"] = (roots, extensions)


_ensure_llm_folder_registry()

_LLAMA_CPP_MIN_VERSION = (0, 3, 48)
_LLAMA_CPP_RELEASES_URL = "https://github.com/JamePeng/llama-cpp-python/releases"
# 有意差异：上游用 _LLAMA_CPP_API_URL 查 GitHub Releases 找 wheel、再用
# subprocess 调 pip 安装。本包不查询、不安装，只按平台给出手动安装指引。
# 保留 _LLAMA_CPP_RELEASES_URL 供指引文案指向发布页。


def _version_tuple(value: str) -> tuple[int, int, int]:
    match = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", str(value or ""))
    return tuple(map(int, match.groups())) if match else (0, 0, 0)


def _llama_install_target() -> dict[str, str | bool]:
    system = platform.system()
    machine = platform.machine().casefold()
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    result: dict[str, str | bool] = {
        "supported": False,
        "system": system,
        "machine": platform.machine(),
        "python_tag": python_tag,
        "release_url": _LLAMA_CPP_RELEASES_URL,
    }
    if system == "Darwin" and machine in {"arm64", "aarch64"}:
        result.update({
            "supported": True,
            "backend": "metal",
            "tag_marker": "-metal-macos-",
            "wheel_suffix": f"-{python_tag}-{python_tag}-macosx_11_0_arm64.whl",
        })
        return result
    if system == "Windows" and machine in {"amd64", "x86_64"}:
        os_marker, wheel_platform = "-win-", "win_amd64"
    elif system == "Linux" and machine in {"amd64", "x86_64"}:
        os_marker, wheel_platform = "-linux-", "linux_x86_64"
    else:
        result["reason"] = "当前系统或 CPU 架构没有可自动选择的官方 wheel。"
        return result
    try:
        import torch
        cuda_version = str(torch.version.cuda or "")
    except Exception:
        cuda_version = ""
    cuda_match = re.match(r"(\d+)\.(\d+)", cuda_version)
    if not cuda_match:
        result["reason"] = "未检测到 PyTorch CUDA 环境，无法安全选择 GPU wheel。"
        return result
    backend = f"cu{cuda_match.group(1)}{cuda_match.group(2)}"
    result.update({
        "supported": True,
        "backend": backend,
        "cuda": cuda_version,
        "tag_marker": f"-{backend}{os_marker}",
        "wheel_suffix": f"-{python_tag}-{python_tag}-{wheel_platform}.whl",
    })
    return result


def _llama_dependency_status() -> dict[str, object]:
    target = _llama_install_target()
    try:
        installed_version = importlib.metadata.version("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError:
        installed_version = ""
    reasons: list[str] = []
    if not installed_version:
        reasons.append("当前未安装 llama-cpp-python")
    elif _version_tuple(installed_version) < _LLAMA_CPP_MIN_VERSION:
        reasons.append(f"当前 llama-cpp-python 版本：{installed_version}")
    if importlib.util.find_spec("diskcache") is None:
        reasons.append("缺少运行依赖：diskcache")
    return {
        **target,
        "installed_version": installed_version or None,
        "needs_install": bool(reasons),
        "reason": "；".join(reasons) or "依赖可用",
        "minimum_version": "0.3.48",
    }


def _llama_manual_hint() -> dict[str, object]:
    """生成手动安装指引：不联网查询、不执行任何安装命令。

    Comfy Registry 明令禁止在节点内用 subprocess 运行时安装包；自动安装改为
    给出「环境识别结果 + 匹配 wheel 的文件名后缀 + 发布页地址」，由用户用
    ComfyUI 自带 Python 自行安装。检测字段完全复用 _llama_install_target，
    因此与上游的逐行对照断言不受影响。
    """
    target = _llama_install_target()
    release_url = str(target.get("release_url") or _LLAMA_CPP_RELEASES_URL)
    suffix = str(target.get("wheel_suffix") or "")
    backend = str(target.get("backend") or "")
    if not target.get("supported"):
        return {
            "success": False,
            "manual": True,
            "message": (
                f"{target.get('reason') or '当前环境无法自动匹配 wheel。'}"
                f"\n请到发布页按系统 / Python 版本选择对应 wheel 手动安装：{release_url}"
            ),
            "release_url": release_url,
        }
    return {
        "success": False,
        "manual": True,
        "message": (
            f"为符合 Comfy Registry 安全规范，本包不自动安装依赖。"
            f"\n请到发布页下载文件名以 {suffix} 结尾的 {backend} wheel，"
            f"用 ComfyUI 自带 Python 执行：python -m pip install <wheel文件> diskcache"
            f"\n安装后完全重启 ComfyUI。发布页：{release_url}"
        ),
        "release_url": release_url,
        "wheel_suffix": suffix,
        "backend": backend,
    }


_routes = getattr(PromptServer, "instance", None)
if _routes is not None:
    _routes = _routes.routes

    @_routes.get("/qg_qwen_prompt_optimizer/llama_status")
    async def qg_qwen_llama_status(_request):
        return web.json_response(_llama_dependency_status())

    @_routes.post("/qg_qwen_prompt_optimizer/install_llama")
    async def qg_qwen_install_llama(request):
        """保留路由名（对照测试断言其存在），但只返回手动安装指引。

        上游在此处执行 subprocess pip install，违反 Comfy Registry 安全标准；
        本包不安装任何包，仅回传匹配当前环境的 wheel 后缀与发布页地址。
        """
        return web.json_response(_llama_manual_hint())


def _models_dir() -> str:
    return str(Path(folder_paths.models_dir))


def _all_choices() -> tuple[list[str], list[str]]:
    all_llms = folder_paths.get_filename_list("LLM")
    return (
        [name for name in all_llms if "mmproj" not in name.casefold()],
        [name for name in all_llms if "mmproj" in name.casefold()],
    )


def _preferred(choices: list[str], marker: str) -> str:
    marker = marker.casefold()
    return next((item for item in choices if marker in item.casefold()), choices[0])


def _resolve(display: str, mmproj: bool) -> str:
    path = folder_paths.get_full_path("LLM", display)
    if path is None:
        raise ValueError(f"找不到所选模型：{display}")
    is_mmproj = "mmproj" in Path(display).name.casefold()
    if is_mmproj != bool(mmproj):
        raise ValueError(f"模型类型不匹配：{display}")
    return path


class QG_QwenPromptOptimizer(io.ComfyNode):
    CATEGORY = "QG 工具"

    @classmethod
    def define_schema(cls):
        t2i, mmproj = _all_choices()
        if not t2i:
            t2i = ["未找到 GGUF 模型"]
        if not mmproj:
            mmproj = ["未找到 mmproj GGUF 模型"]
        return io.Schema(
            node_id="QG_QwenPromptOptimizer",
            category=cls.CATEGORY,
            inputs=[
                io.String.Input("用户提示词", default="", multiline=True,
                                dynamic_prompts=False),
                io.Combo.Input("文生图模型", options=t2i,
                               default=_preferred(t2i, "PE-T2I")),
                io.Combo.Input("图生图模型", options=t2i,
                               default=_preferred(t2i, "PE-I2I")),
                io.Combo.Input("视觉模型", options=mmproj,
                               default=_preferred(mmproj, "PE-I2I")),
                io.Combo.Input("输出语言", options=["自动", "中文", "English"], default="自动"),
                io.Boolean.Input("透明背景", default=False),
                io.Int.Input("种子值", default=0, min=0, max=0xFFFFFFFF),
                io.Combo.Input("种子模式", options=["固定", "随机"], default="固定"),
                io.Combo.Input(
                    "卸载模型",
                    options=["自动", "保持加载", "运行后自动卸载", "运行前后自动卸载"],
                    default="自动"),
                *[io.Image.Input(f"图像_{index:02d}", optional=True)
                  for index in range(1, 11)],
                # 与上游对齐：可接一段自定义系统提示词（skill），不接则用内置系统提示词。
                # 强制输入（forceInput）让它在画布上是输入槽而不是文本框。
                io.String.Input(
                    "自定义skill", force_input=True, optional=True, tooltip=(
                        "接一段自定义要求作为系统提示词；不接或留空就用内置提示词。"
                        "输出格式由节点自动处理，输出语言和透明背景仍由下面的控件决定。")),
            ],
            outputs=[
                io.String.Output("prompt"),
                io.String.Output("json"),
                io.Boolean.Output("是否反推"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, 种子值=0, **kwargs):
        return max(0, min(0xFFFFFFFF, int(种子值)))

    @classmethod
    def execute(cls, **kwargs):
        # V1 形态的 optimize() 返回 {"ui": {"seed": [...]}, "result": (...)}；
        # NodeOutput.from_dict 正是这条老契约的官方承接入口。
        hidden = getattr(cls, "hidden", None)
        unique_id = getattr(hidden, "unique_id", None)
        return io.NodeOutput.from_dict(
            cls().optimize(unique_id=unique_id, **kwargs))

    def optimize(
        self,
        用户提示词,
        文生图模型,
        图生图模型,
        视觉模型,
        输出语言,
        透明背景,
        种子值,
        种子模式="固定",
        卸载模型="自动",
        unique_id=None,
        自定义skill=None,
        **kwargs,
    ):
        if isinstance(卸载模型, bool):
            卸载模型 = "运行后自动卸载" if 卸载模型 else "保持加载"
        images = collect_images(kwargs)
        has_images = bool(images)
        reverse_mode = has_images and not str(用户提示词 or "").strip()
        if reverse_mode:
            model_display = 文生图模型
            base_system = REVERSE_SYSTEM_PROMPT
            prompt_input = reverse_prompt_instruction(bool(透明背景))
        elif has_images:
            model_display = 图生图模型
            base_system = I2I_SYSTEM_PROMPT
            prompt_input = str(用户提示词 or "").strip()
        else:
            model_display = 文生图模型
            base_system = T2I_SYSTEM_PROMPT
            prompt_input = str(用户提示词 or "").strip()

        if 透明背景 and not reverse_mode:
            prompt_input = rewrite_user_prompt_for_transparency(用户提示词, True)

        # 自定义 skill：与上游同源逻辑。去掉 BOM 和首尾空白后，若与内置系统提示词
        # 不同就整体替换，并在末尾重新声明输出契约，防止 skill 自带 contradictory
        # 的格式要求盖过节点的 JSON 输出。图像模式才声明 ratio_follow 字段。
        custom_system = str(自定义skill or "")
        normalized_skill = " ".join(custom_system.lstrip("\ufeff").split())
        if normalized_skill and normalized_skill != " ".join(base_system.split()):
            base_system = (
                "Optimize the image prompt using these requirements:\n\n"
                + custom_system
                + "\n\nNODE OUTPUT CONTRACT (overrides conflicting format instructions): "
                'Return only JSON: {"rewritten_prompt":"complete final image prompt",'
                '"wh_ratio":"requested width:height ratio or empty string"'
                + (',"ratio_follow":"canvas image tag, e.g. <image1>, or empty string"'
                   if has_images and not reverse_mode else "")
                + "}. rewritten_prompt must be non-empty. No analysis or Markdown fences. "
                + ("ratio_follow is the exact tag of the supplied canvas image, such as "
                   "<image1>, whose aspect ratio should be followed when no explicit ratio "
                   "is requested. Never fill both wh_ratio and ratio_follow; leave "
                   "ratio_follow empty if wh_ratio is specified or no canvas image applies. "
                   if has_images and not reverse_mode else "")
                + "Put all requested content inside rewritten_prompt."
            )
        system_prompt = _rewrite_language_rules(
            base_system,
            输出语言,
            str(用户提示词 or ""),
            transparent_background=bool(透明背景),
            reverse_mode=reverse_mode,
        )
        model_path = _resolve(model_display, mmproj=False)
        mmproj_path = _resolve(视觉模型, mmproj=True)

        seed = max(0, min(0xFFFFFFFF, int(种子值)))

        result = QwenImageRuntime.complete(
            model_path=model_path,
            mmproj_path=mmproj_path,
            system_prompt=system_prompt,
            user_prompt=prompt_input,
            images=images,
            prompt_mode="I2I" if (has_images and not reverse_mode) else "T2I",
            seed=seed,
            unload_mode=卸载模型,
            reverse_mode=reverse_mode,
            output_language=输出语言,
            original_user_prompt=str(用户提示词 or ""),
            transparent_background=bool(透明背景),
        )
        return {
            "ui": {"seed": [seed]},
            "result": (
                prompt_text_from_result(result, bool(透明背景)),
                json_text_from_result(result, bool(透明背景)),
                reverse_mode,
            ),
        }


NODE_CLASS_MAPPINGS = {"QG_QwenPromptOptimizer": QG_QwenPromptOptimizer}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_QwenPromptOptimizer": "QG Qwen image 2.1 提示词优化"}
