# -*- coding: utf-8 -*-
"""QG_KandinskyImageSR：自写架构与官方权重对齐的回归测试。

不加载 8.1GB 权重、不需要 Ampere 显卡、不联网。核心断言是 state_dict 的
key 与形状逐项对齐官方 757 张量——这是官方权重能加载进本包架构的充要条件。

运行：python_embeded\\python.exe tests\\test_kandinsky_isr.py
"""

import importlib
import json
import os
import pathlib
import sys
import tempfile
import types

import torch

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
ok = 0
fail = 0


def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print("PASS", name)
    else:
        fail += 1
        print("FAIL", name, detail)


def load_pkg():
    name = "_qg_kisr_test_pkg"
    if name not in sys.modules:
        v = types.ModuleType(name)
        v.__path__ = [str(PKG)]
        sys.modules[name] = v
    return name


def main():
    global ok, fail
    # 本测试依赖可用的 diffusers（含 Kandinsky5* 类）。portable 环境的
    # diffusers 与 huggingface_hub 版本冲突，导入即失败——这种环境下明确
    # 跳过而不是判失败，避免污染全量 test_*.py 的结果。请用 Leopard Python
    # 或任意 diffusers 正常的解释器跑本测试。
    try:
        import diffusers  # noqa: F401
        from diffusers.models.transformers import transformer_kandinsky  # noqa: F401
    except Exception as exc:
        print("SKIP Kandinsky ISR 测试：当前解释器无法导入 diffusers/Kandinsky5（%s）。"
              "请用 diffusers 正常的解释器运行。" % type(exc).__name__)
        return 0

    sys.path.insert(0, str(PKG))
    # comfy_api / folder_paths 来自 ComfyUI 根；可用环境变量覆盖。
    # 本节点依赖 diffusers，portable 环境的 diffusers 与 huggingface_hub
    # 版本冲突无法导入，故默认取 Leopard 环境（diffusers 0.40 含 Kandinsky5 类）。
    comfy_root = os.environ.get("QG_COMFY_ROOT") or r"D:/Program Files/Leopard-cat-meow-ComfyUI-v5/ComfyUI"
    if pathlib.Path(comfy_root).is_dir():
        sys.path.insert(0, comfy_root)
    pkg = load_pkg()

    tf = importlib.import_module(pkg + ".kandinsky_isr.transformer")
    node = importlib.import_module(pkg + ".kandinsky_isr_node")

    # ---- 1. 节点声明契约 ----
    check("注册 key 唯一",
          list(node.NODE_CLASS_MAPPINGS) == ["QG_KandinskyImageSR"],
          str(list(node.NODE_CLASS_MAPPINGS)))
    check("显示名带 QG 前缀",
          node.NODE_DISPLAY_NAME_MAPPINGS["QG_KandinskyImageSR"] == "QG Kandinsky 超分")
    cls = node.QGKandinskyImageSR
    check("类继承 io.ComfyNode", cls.__mro__[1].__name__ == "ComfyNode", str(cls.__mro__[:2]))

    # ---- 2. transformer 构造契约 ----
    T = tf.KandinskyImageSRBakedTransformer3DModel
    check("保留 FP32 模块清单",
          "time_embed_table" in T._keep_in_fp32_modules
          and "xattn_bias_table" in T._keep_in_fp32_modules)
    check("repeated blocks 已声明", bool(T._repeated_blocks))

    m = T()
    sd = m.state_dict()
    check("state_dict 757 张量", len(sd) == 757, "实际 %d" % len(sd))

    # ---- 3. 与官方 757 key 逐项对齐 ----
    # 基准 JSON 由官方 transformer 的 state_dict 导出后随包保存。测试只读基准、
    # 不实例化官方模型——两个 50 层大模型同时驻留会耗尽内存导致 segfault。
    baseline_path = HERE / "kandinsky_official_keys.json"
    if baseline_path.is_file():
        ka_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        ka = {k: tuple(v) for k, v in ka_raw.items()}
        kb = {k: tuple(v.shape) for k, v in sd.items()}
        check("官方基准 key 数 757", len(ka) == 757, "实际 %d" % len(ka))
        check("无缺失 key", not (set(ka) - set(kb)), str(sorted(set(ka) - set(kb))[:3]))
        check("无多余 key", not (set(kb) - set(ka)), str(sorted(set(kb) - set(ka))[:3]))
        mismatch = [(k, ka[k], kb[k]) for k in set(ka) & set(kb) if ka[k] != kb[k]]
        check("形状逐项一致", not mismatch, str(mismatch[:3]))
    else:
        print("SKIP 官方 key 对照：缺少基准 tests/kandinsky_official_keys.json")

    # ---- 4. pipeline 与工具函数 ----
    pipe_mod = importlib.import_module(pkg + ".kandinsky_isr.pipeline")
    check("creativity 9 档预设",
          all(len(v) == 9 for v in pipe_mod.CREATIVITY_TIMESTEPS.values()))
    check("x1/x2/x4 均预设", set(pipe_mod.CREATIVITY_TIMESTEPS) == {1, 2, 4})

    tiling = importlib.import_module(pkg + ".kandinsky_isr.tiling")
    check("tile_positions 末块贴边",
          tiling.tile_positions(100, 32, 16)[-1] == 68)
    pad, h, w = tiling.pad_to_min_tile(torch.zeros(1, 3, 10, 12), 32)
    check("pad_to_min_tile 保留原始高宽", (h, w) == (10, 12) and pad.shape[-2:] == (32, 32))
    win = tiling.boundary_aware_window(8, 8, top=True, bottom=True, left=True, right=True, device=torch.device("cpu"))
    check("边界窗全 1", bool((win == 1.0).all()))

    # ---- 5. 空 batch 与非法参数拦截 ----
    inst = cls()
    empty = inst.upscale(torch.empty(0, 16, 16, 3), "x.pth", "x4", 4, "low_vram")
    check("空 batch 直接返回", tuple(empty[0].shape) == (0, 16, 16, 3))
    for label, img, f, cr in (
        ("非法倍率", torch.rand(1, 8, 8, 3), "x9", 4),
        ("非法 creativity", torch.rand(1, 8, 8, 3), "x4", 9),
        ("通道数错误", torch.rand(1, 8, 8, 4), "x4", 4),
    ):
        try:
            inst.upscale(img, "x.pth", f, cr, "low_vram")
            check(label + " 被拦截", False, "未抛异常")
        except ValueError:
            check(label + " 被拦截", True)

    # ---- 6. 量化权重发现（相对导入回归） ----
    # 历史 bug：quant_model_paths() 用 __import__(".kandinsky_isr.packed")，
    # 在真实包上下文抛 ModuleNotFoundError 被 except 吞掉，量化选项永远为空。
    # 这里在临时 diffusion_models 目录放置假量化权重，验证发现逻辑确实生效。
    import folder_paths
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="qgk_quant_"))
    dm = tmp_root / "diffusion_models"
    quant_dir = dm / node.QUANT_DIR
    quant_dir.mkdir(parents=True)
    (quant_dir / "fake-model.gguf").write_bytes(b"fake")
    original_get_paths = folder_paths.get_folder_paths
    folder_paths.get_folder_paths = lambda name: [str(dm)]
    try:
        found = node.quant_model_paths()
    finally:
        folder_paths.get_folder_paths = original_get_paths
    check("量化权重可被发现", "fake-model.gguf" in found, str(found))

    # ---- 7. 语法与版权声明 ----
    lic = PKG / "kandinsky_isr" / "LICENSE-UPSTREAM.txt"
    check("随包保留 MIT 声明",
          lic.is_file() and "MIT License" in lic.read_text(encoding="utf-8"))

    print("\nTOTAL ok=%d fail=%d" % (ok, fail))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
