# -*- coding: utf-8 -*-
"""QG_LightImageSR：Kandinsky 轻量等价超分节点回归。

覆盖 V3 声明、x1/x2/x4 倍率换算、creativity 混合极值、RGBA、空 batch、
模块级缓存键、i18n / 文档登记，以及「不搬第三方代码」的静态约束。
算法测试用 stub 模型，不依赖真实权重、网络或 ComfyUI 运行时。

运行：python_embeded\\python.exe tests\\test_light_imagesr.py
"""
import importlib
import json
import pathlib
import sys
import types

import torch
import torch.nn.functional as F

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


pkg_name = "_qg_light_imagesr_test_pkg"
if pkg_name not in sys.modules:
    virtual = types.ModuleType(pkg_name)
    virtual.__path__ = [str(PKG)]
    sys.modules[pkg_name] = virtual
m = importlib.import_module(pkg_name + ".light_imagesr_node")


# ---------- 一、V3 声明 ----------
info = m.QGLightImageSR.GET_NODE_INFO_V1()
required = info["input"]["required"]
check("node_id 与显示名", m.NODE_CLASS_MAPPINGS["QG_LightImageSR"] is m.QGLightImageSR
      and m.NODE_DISPLAY_NAME_MAPPINGS["QG_LightImageSR"] == "QG 轻量超分")
check("输入顺序对齐 Kandinsky 口径",
      list(required) == ["image", "model", "upscale_factor", "creativity", "memory_mode"],
      str(list(required)))
check("倍率默认 x4 且三档齐全",
      required["upscale_factor"][1]["default"] == "x4"
      and set(required["upscale_factor"][1]["options"]) == {"x1", "x2", "x4"},
      str(required["upscale_factor"]))
check("creativity 默认 4 范围 0-8",
      required["creativity"][1]["default"] == 4
      and required["creativity"][1]["min"] == 0
      and required["creativity"][1]["max"] == 8)
check("creativity 是滑块", "display" in required["creativity"][1]
      and "slider" in str(required["creativity"][1]["display"]))
check("显存模式默认 low_vram",
      required["memory_mode"][1]["default"] == "low_vram")
check("输出一张命名 image",
      info["output"] == ["IMAGE"] and info["output_name"] == ["image"],
      str((info["output"], info["output_name"])))
check("execute 为 classmethod",
      isinstance(m.QGLightImageSR.__dict__["execute"], classmethod)
      and isinstance(m.QGLightImageSR.__dict__["define_schema"], classmethod))


# ---------- 二、算法（stub 模型，不依赖真实权重） ----------
class FakeModel:
    def to(self, device):
        return self


class FakeDescriptor:
    scale = 4.0
    model = FakeModel()


def fake_invoke(descriptor, rgb, tile, device):
    """模拟一个 4x 模型：最近邻放大，输出确定可比对。"""
    h, w = int(rgb.shape[2]), int(rgb.shape[3])
    return F.interpolate(rgb, size=(h * 4, w * 4), mode="nearest")


real_load, real_invoke = m.load_model, m._invoke_model
m.load_model = lambda name: FakeDescriptor()
m._invoke_model = fake_invoke

# 注入最小 comfy.model_management stub，让 upscale 能在无运行时环境下执行
fake_mm = types.ModuleType("comfy.model_management")
fake_mm.get_torch_device = lambda: torch.device("cpu")
saved_mm = sys.modules.get("comfy.model_management")
sys.modules["comfy.model_management"] = fake_mm

try:
    node = m.QGLightImageSR()
    source = torch.rand(1, 8, 12, 3)

    for factor, expect in (("x4", (1, 32, 48, 3)),
                           ("x2", (1, 16, 24, 3)),
                           ("x1", (1, 8, 12, 3))):
        out = node.upscale(source, "fake.pth", factor, 4, "low_vram")[0]
        check("%s 输出尺寸" % factor, tuple(out.shape) == expect, str(tuple(out.shape)))
        check("%s 像素在 0-1" % factor, float(out.min()) >= 0 and float(out.max()) <= 1)

    # creativity=0 应等价于纯插值基线
    # 节点出口会 clamp 到 0-1（ComfyUI IMAGE 约定），基线同样钳制后再比。
    baseline = F.interpolate(source.permute(0, 3, 1, 2), size=(16, 24),
                             mode="bicubic", align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
    zero = node.upscale(source, "fake.pth", "x2", 0, "low_vram")[0]
    check("creativity=0 等于插值基线", torch.allclose(zero, baseline, atol=1e-6),
          "maxdiff=%.6f" % float((zero - baseline).abs().max()))

    # creativity=8 应等于模型输出（stub 下经过插值回目标尺寸）
    eight = node.upscale(source, "fake.pth", "x2", 8, "low_vram")[0]
    check("creativity=8 偏离基线", not torch.allclose(eight, baseline, atol=1e-3),
          "maxdiff=%.6f" % float((eight - baseline).abs().max()))

    # 单调性：4 的混合应落在 0 与 8 之间
    mid = node.upscale(source, "fake.pth", "x2", 4, "low_vram")[0]
    d0 = float((zero - baseline).abs().mean())
    d4 = float((mid - baseline).abs().mean())
    d8 = float((eight - baseline).abs().mean())
    check("creativity 混合单调递增", d0 <= d4 <= d8, "%.6f/%.6f/%.6f" % (d0, d4, d8))

    # RGBA
    rgba = torch.rand(1, 8, 12, 4)
    out = node.upscale(rgba, "fake.pth", "x2", 4, "low_vram")[0]
    check("RGBA 保持 4 通道", tuple(out.shape) == (1, 16, 24, 4), str(tuple(out.shape)))

    # 空 batch
    empty = torch.empty(0, 8, 12, 3)
    out = node.upscale(empty, "fake.pth", "x4", 4, "low_vram")[0]
    check("空 batch 原样返回", tuple(out.shape) == (0, 8, 12, 3), str(tuple(out.shape)))

    # 参数校验
    for bad in (-1, 9, 1.5):
        try:
            node.upscale(source, "fake.pth", "x4", bad, "low_vram")
            check("非法 creativity %s 被拒" % bad, False)
        except ValueError:
            check("非法 creativity %s 被拒" % bad, True)
finally:
    m.load_model, m._invoke_model = real_load, real_invoke
    if saved_mm is None:
        sys.modules.pop("comfy.model_management", None)
    else:
        sys.modules["comfy.model_management"] = saved_mm


# ---------- 三、源码静态约束 ----------
src = (PKG / "light_imagesr_node.py").read_text(encoding="utf-8")
check("未引用 Kandinsky 运行时或权重",
      "_upstream" not in src and "Kandinsky-ImageSR-2.0-BF16" not in src
      and "diffusers" not in src)
check("模型缓存键含文件指纹", "st_mtime_ns" in src and "MODEL_CACHE" in src)
check("无实例状态赋值", "self." not in src.replace("self.training", ""))
check("调用框架 tiled_scale 而非自抄分块", "comfy.utils.tiled_scale" in src
      and "spandrel" in src)


# ---------- 四、i18n 与文档 ----------
for path, key, label in (
    ("locales/zh/nodeDefs.json", "QG_LightImageSR", "display_name"),
    ("translations/zh-CN/Nodes/ComfyUI-QG-Multipack.json", "QG_LightImageSR", "title"),
):
    data = json.loads((PKG / path).read_text(encoding="utf-8"))
    check("%s 节点数 34" % path.split("/")[-1], len(data) == 34, str(len(data)))
    check("%s 标题" % path.split("/")[-1],
          data[key][label] == "QG 轻量超分", str(data[key].get(label)))

readme = (PKG / "README.md").read_text(encoding="utf-8")
source_notes = (PKG / "SOURCE-NOTES.md").read_text(encoding="utf-8")
check("README 覆盖 34 节点", "覆盖全部 34 个节点" in readme)
check("README 有节点条目", "`QG_LightImageSR`" in readme)
check("SOURCE-NOTES 声明 0% 复制", "| `QG_LightImageSR` | ✅ 原创（参照规格） |" in source_notes
      and "| 0% |" in source_notes)
check("README 概括句 34/30", "34 个节点里 30 个" in readme)


print("\n== 结果 %d/%d ==" % (ok, ok + fail))
sys.exit(0 if fail == 0 else 1)
