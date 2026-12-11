# -*- coding: utf-8 -*-
"""QG_TextWatermark：截图等价水印节点回归。

覆盖 V3 声明、颜色/通道归一、文字透明度、隔行平铺与旋转、批量与空 batch，
以及 i18n / 文档登记。不依赖参考插件源码、真实模型或网络。

运行：python_embeded\\python.exe tests\\test_text_watermark.py
"""
import importlib
import json
import pathlib
import sys
import types

import numpy as np
import torch
from PIL import Image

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


pkg_name = "_qg_text_watermark_test_pkg"
if pkg_name not in sys.modules:
    virtual = types.ModuleType(pkg_name)
    virtual.__path__ = [str(PKG)]
    sys.modules[pkg_name] = virtual
TW = importlib.import_module(pkg_name + ".text_watermark_node")


# ------------------------------------------------------------------- 声明契约
check("注册 key 唯一",
      list(TW.NODE_CLASS_MAPPINGS) == ["QG_TextWatermark"],
      str(list(TW.NODE_CLASS_MAPPINGS)))
check("显示名保留 QG 前缀",
      TW.NODE_DISPLAY_NAME_MAPPINGS["QG_TextWatermark"] == "QG 添加水印")
info = TW.QGTextWatermark.GET_NODE_INFO_V1()
required = info["input"]["required"]
check("输入顺序与截图一致",
      list(required) == ["image", "text", "text_color", "text_size",
                         "text_opacity", "text_angle", "text_space"],
      str(list(required)))
check("输出一张 IMAGE",
      info["output"] == ["IMAGE"] and info["output_name"] == ["image"],
      str((info["output"], info["output_name"])))
check("文本默认值为截图文案",
      required["text"][1]["default"] == "仅限办理驾驶证使用")
check("文本为多行输入", required["text"][1].get("multiline") is True)
check("颜色默认为白色", required["text_color"][1]["default"] == "#FFFFFF")
check("字号默认/范围", required["text_size"][1]["default"] == 100
      and required["text_size"][1]["min"] == 10
      and required["text_size"][1]["max"] == 100)
check("透明度默认/范围", required["text_opacity"][1]["default"] == 1.0
      and required["text_opacity"][1]["min"] == 0.0
      and required["text_opacity"][1]["max"] == 1.0)
check("角度默认/范围", required["text_angle"][1]["default"] == 30
      and required["text_angle"][1]["min"] == 0
      and required["text_angle"][1]["max"] == 360)
check("间距默认/范围", required["text_space"][1]["default"] == 200
      and required["text_space"][1]["min"] == 10
      and required["text_space"][1]["max"] == 200)
check("四个数值均为滑块（与原节点 display=slider 一致）",
      all(required[k][1].get("display") == "slider" for k in
          ("text_size", "text_opacity", "text_angle", "text_space")),
      str({k: required[k][1].get("display") for k in
           ("text_size", "text_opacity", "text_angle", "text_space")}))


# ------------------------------------------------------------------- 图像归一
white = TW._to_pil_rgb(np.ones((4, 6, 3), dtype=np.float32))
check("RGB 帧转 RGBA", white.mode == "RGBA" and white.size == (6, 4))
rgba = np.zeros((2, 2, 4), dtype=np.float32)
rgba[..., :3] = 1.0
merged = TW._to_pil_rgb(rgba)
check("透明像素按白底合成", merged.getpixel((0, 0))[:3] == (255, 255, 255),
      str(merged.getpixel((0, 0))))
gray = TW._to_pil_rgb(np.zeros((2, 3, 1), dtype=np.float32))
check("单通道补成 RGBA", gray.mode == "RGBA" and gray.getpixel((0, 0)) == (0, 0, 0, 255))
two_ch = TW._to_pil_rgb(np.zeros((2, 3, 2), dtype=np.float32))
check("双通道取第一通道", two_ch.getpixel((0, 0)) == (0, 0, 0, 255))


# ------------------------------------------------------------------- 单元与画布
font, used = TW.load_font(TW.font_choices()[1], 30)
check("使用随包中文字体", used == "NotoSansSC-VF.ttf", used)
opaque = TW._text_tile("测试", font, (255, 0, 0), 1.0, 4)
half = TW._text_tile("测试", font, (255, 0, 0), 0.5, 4)
check("尺寸一致，透明度改变 alpha",
      opaque.size == half.size
      and max(opaque.getchannel("A").getdata())
      > max(half.getchannel("A").getdata()))
layer = TW._tiled_layer(120, 90, opaque, 30, 8)
side = int(round((120 ** 2 + 90 ** 2) ** 0.5))
check("旋转画布覆盖对角线", layer.size == (side, side), str(layer.size))
check("旋转后内容不为全透明", max(layer.getchannel("A").getdata()) > 0)
check("角度 0 与 30 不同",
      np.any(np.asarray(layer) != np.asarray(TW._tiled_layer(120, 90, opaque, 0, 8))))


# ------------------------------------------------------------------- 执行语义
base = torch.ones(1, 180, 240, 3)
out = TW.QGTextWatermark.execute(
    base, "仅限办理驾驶证使用", "#000000", 100, 1.0, 30, 200)[0]
check("输出形状不变", tuple(out.shape) == tuple(base.shape), str(tuple(out.shape)))
check("输出落在 0~1", float(out.min()) >= 0 and float(out.max()) <= 1)
check("水印确实改变像素", bool((out != base).any()))
zero = TW.QGTextWatermark.execute(
    base, "测试", "#000000", 30, 0.0, 30, 20)[0]
check("透明度 0 原样返回", bool((zero == base).all()))
empty = TW.QGTextWatermark.execute(
    torch.empty(0, 180, 240, 3), "测试", "#FFFFFF", 30, 1.0, 30, 20)[0]
check("空 batch 不崩", tuple(empty.shape) == (0, 180, 240, 3), str(tuple(empty.shape)))
multi = TW.QGTextWatermark.execute(
    torch.ones(2, 180, 240, 3), "第一行\n第二行", "#000000", 40, 0.8, 15, 10)[0]
check("多行与批量逐帧处理",
      tuple(multi.shape) == (2, 180, 240, 3) and bool((multi != 1).any()))
bad_color = TW.QGTextWatermark.execute(
    base, "测试", "not-a-color", 20, 0.5, 0, 10)[0]
check("非法颜色不崩", tuple(bad_color.shape) == tuple(base.shape))


# ------------------------------------------------------------------- 登记与来源
nd = json.loads((PKG / "locales" / "zh" / "nodeDefs.json").read_text(encoding="utf-8"))
tr = json.loads((PKG / "translations" / "zh-CN" / "Nodes"
                 / "ComfyUI-QG-Multipack.json").read_text(encoding="utf-8"))
check("两份词表均 34 节点", len(nd) == len(tr) == 34, "%d/%d" % (len(nd), len(tr)))
check("nodeDefs 控件全中文",
      set(nd["QG_TextWatermark"]["inputs"]) == set(required))
check("translations 控件全中文",
      set(tr["QG_TextWatermark"]["inputs"]) == set(required)
      and set(tr["QG_TextWatermark"]["widgets"]) == set(required) - {"image"})
readme = (PKG / "README.md").read_text(encoding="utf-8")
check("README 表格登记", "| `QG_TextWatermark` |" in readme)
check("README 专章登记", "### `QG_TextWatermark` 添加水印" in readme)
check("README 节点数 34", "覆盖全部 34 个节点" in readme)
source_notes = (PKG / "SOURCE-NOTES.md").read_text(encoding="utf-8")
check("SOURCE-NOTES 登记", "| `QG_TextWatermark` |" in source_notes)
notices = (PKG / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
check("第三方声明写明 spec 参考", "QG_TextWatermark" in notices
      and "functional/spec reference" in notices)
init_src = (PKG / "__init__.py").read_text(encoding="utf-8")
check("__init__ 注册模块", '("text_watermark_node", "添加水印")' in init_src)
src = (PKG / "text_watermark_node.py").read_text(encoding="utf-8")
code_body = src.split('"""', 2)[2] if src.count('"""') >= 2 else src
check("未引用参考插件源码或字体", "import hivision" not in code_body
      and "HivisionIDPhotos-ComfyUI" not in code_body
      and "青鸟华光" not in code_body)

print()
print("TOTAL ok=%d fail=%d" % (ok, fail))
sys.exit(1 if fail else 0)
