# -*- coding: utf-8 -*-
"""QG_FaceComparator：人脸比对节点回归（合并自 ComfyUI-QG-FaceCompare v0.1.0）。

覆盖 V3 声明、I/O 契约、辅助函数与 compare 全分支（注入假模型，不下载
buffalo_l、不启动 ComfyUI），以及 i18n / 依赖声明的一致性。

运行：python_embeded\\python.exe tests\\test_face_compare.py
"""
import importlib
import json
import os
import pathlib
import sys
import types
import warnings

import numpy as np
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


pkg_name = "_qg_face_compare_test_pkg"
if pkg_name not in sys.modules:
    virtual = types.ModuleType(pkg_name)
    virtual.__path__ = [str(PKG)]
    sys.modules[pkg_name] = virtual
m = importlib.import_module(pkg_name + ".face_compare_node")

# ---------- 注册契约（V3） ----------
check("单节点注册", list(m.NODE_CLASS_MAPPINGS) == ["QG_FaceComparator"],
      str(list(m.NODE_CLASS_MAPPINGS)))
check("显示名", m.NODE_DISPLAY_NAME_MAPPINGS["QG_FaceComparator"]
      == "QG 人脸比对")
check("V3 类（继承 io.ComfyNode）", hasattr(m.QGFaceComparator, "GET_NODE_INFO_V1")
      and hasattr(m.QGFaceComparator, "define_schema"))
check("CATEGORY 为本包口径", m.QGFaceComparator.CATEGORY == "QG 工具")
check("DESCRIPTION 为英文 ASCII",
      bool(m.QGFaceComparator.DESCRIPTION)
      and all(ord(c) < 128 for c in m.QGFaceComparator.DESCRIPTION))

# ---------- INPUT / OUTPUT 契约（走 V3 兼容视图） ----------
info = m.QGFaceComparator.GET_NODE_INFO_V1()
req = info["input"]["required"]
check("三个必填参数", list(req) == ["image1", "image2", "similarity_threshold"],
      str(list(req)))
check("image1 是 IMAGE", req["image1"][0] == "IMAGE")
check("image2 是 IMAGE", req["image2"][0] == "IMAGE")
thr = req["similarity_threshold"]
check("阈值是 FLOAT", thr[0] == "FLOAT")
check("阈值默认/范围/步长",
      thr[1]["default"] == 0.65 and thr[1]["min"] == 0.0
      and thr[1]["max"] == 1.0 and thr[1]["step"] == 0.01,
      str(thr[1]))
check("阈值滑块显示", thr[1].get("display") == "slider")
check("输出类型三件套", info["output"] == ["STRING", "BOOLEAN", "FLOAT"],
      str(info["output"]))
check("输出名", info["output_name"] == ["text", "is_same_person", "similarity"],
      str(info["output_name"]))

# ---------- 辅助函数 ----------
providers, ctx = m._runtime_providers()
check("CPU provider 可用", "CPUExecutionProvider" in providers, str(providers))
check("ctx 合法", ctx in (0, -1), f"ctx={ctx}")

v = np.array([3.0, 4.0])
check("余弦 同向量=1", abs(m._cosine_similarity(v, v) - 1.0) < 1e-9)
check("余弦 正交=0", abs(m._cosine_similarity([1, 0], [0, 1])) < 1e-9)
check("余弦 反向=-1", abs(m._cosine_similarity([1, 0], [-1, 0]) + 1.0) < 1e-9)
check("余弦 零向量=0", m._cosine_similarity([0, 0], [1, 1]) == 0.0)
check("余弦 长度不等=0", m._cosine_similarity([1, 2], [1]) == 0.0)


class _Face:
    def __init__(self, bbox, emb):
        self.bbox = np.array(bbox)
        self.normed_embedding = np.array(emb)


big = _Face([0, 0, 100, 100], [1.0, 0.0])
small = _Face([0, 0, 10, 10], [0.0, 1.0])
check("多脸取面积最大", m._pick_face([small, big]) is big)
check("空脸列表返回 None", m._pick_face([]) is None)

img = torch.zeros(1, 2, 2, 3)
img[0, 0, 0] = torch.tensor([1.0, 0.0, 0.0])  # 红
bgr = m._to_bgr(img)
check("BGR 形状正确", bgr.shape == (2, 2, 3), str(bgr.shape))
check("BGR uint8", bgr.dtype == np.uint8)
check("RGB->BGR 通道交换", list(bgr[0, 0]) == [0, 0, 255], str(bgr[0, 0]))
batch2 = torch.zeros(2, 2, 2, 3)
batch2[1, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
check("batch>1 取首帧", not m._to_bgr(batch2).any())


def _raises(exc_type, fn, *args):
    try:
        fn(*args)
        return False
    except exc_type:
        return True
    except Exception:
        return False


check("非张量输入抛 TypeError", _raises(TypeError, m._to_bgr, "x"))
check("非 4 维输入抛 ValueError", _raises(ValueError, m._to_bgr, torch.zeros(2, 2, 3)))

# 边界：空 batch 抛友好 ValueError（而非裸 IndexError）
try:
    m._to_bgr(torch.zeros(0, 8, 8, 3))
    check("空 batch 抛 ValueError", False, "未抛异常")
except ValueError as e:
    check("空 batch 抛 ValueError", "batch" in str(e), str(e))
except Exception as e:
    check("空 batch 抛 ValueError", False, f"抛了 {type(e).__name__}")

# 边界：NaN/Inf 被清洗，转换结果全为有限 uint8、无警告噪声
nanimg = torch.zeros(1, 2, 2, 3)
nanimg[0, 0, 0] = float("nan")
nanimg[0, 0, 1] = float("inf")
with warnings.catch_warnings():
    warnings.simplefilter("error")  # 任何警告都视为失败
    try:
        cleaned = m._to_bgr(nanimg)
        check("NaN/Inf 清洗无警告",
              cleaned.dtype == np.uint8 and cleaned.shape == (2, 2, 3))
    except Warning as w:
        check("NaN/Inf 清洗无警告", False, str(w))

# ---------- compare 分支（注入假模型，不下载） ----------
class _FakeApp:
    def __init__(self, faces):
        self.faces = faces

    def get(self, _bgr):
        return self.faces


def _inject(faces1, faces2):
    """两次 app.get 分别返回 faces1 / faces2。"""
    calls = {"i": 0}

    class App:
        def get(self, _bgr):
            res = faces1 if calls["i"] == 0 else faces2
            calls["i"] += 1
            return res

    m._get_app = lambda: (App(), -1)


# 走 V3 的 execute classmethod，验证 V3 包装也能透传结果
img_a = torch.zeros(1, 2, 2, 3)
img_b = torch.zeros(1, 2, 2, 3)

# 同一个人：相同 embedding，score=1 > 0.65
_inject([big], [big])
out = m.QGFaceComparator.execute(img_a, img_b, 0.65)
text, same, score = out[0], out[1], out[2]
check("同一人 is_same=True", same is True)
check("同一人 score=1", abs(score - 1.0) < 1e-9, str(score))
check("同一人文本含'同一人'", "同一人" in text and "不是" not in text, text)
check("同一人文本含阈值", "0.65" in text, text)

# 不同人：正交 embedding，score=0 <= 0.65
_inject([big], [small])
out = m.QGFaceComparator.execute(img_a, img_b, 0.65)
text, same, score = out[0], out[1], out[2]
check("不同人 is_same=False", same is False)
check("不同人 score=0", abs(score) < 1e-9, str(score))
check("不同人文本含'不是同一人'", "不是同一人" in text, text)

# 阈值边界严格大于
half1 = _Face([0, 0, 10, 10], [1.0, 0.0])
half2 = _Face([0, 0, 10, 10], [0.5, 0.8660254037844386])
_inject([half1], [half2])
_, _, boundary = m.QGFaceComparator.execute(img_a, img_b, 0.0)
check("边界 score 在 (0,1) 内", 0.0 < float(boundary) < 1.0, str(boundary))
_inject([half1], [half2])
_, same_at, _ = m.QGFaceComparator.execute(img_a, img_b, float(boundary))
check("score==阈值时 False（严格大于）", same_at is False,
      f"score={boundary} same={same_at}")
_inject([half1], [half2])
_, same_below, _ = m.QGFaceComparator.execute(img_a, img_b, float(boundary) - 0.01)
check("score>阈值时 True", same_below is True, f"same={same_below}")

# 无人脸分支
_inject([], [big])
text, same, score = m.QGFaceComparator.execute(img_a, img_b, 0.65)
check("图1无人脸 False/0", same is False and float(score) == 0.0)
check("图1无人脸错误文本", "未检测到人脸" in text and "第一张" in text, text)
_inject([big], [])
text, same, score = m.QGFaceComparator.execute(img_a, img_b, 0.65)
check("图2无人脸 False/0", same is False and float(score) == 0.0)
check("图2无人脸错误文本", "未检测到人脸" in text and "第二张" in text, text)

# ---------- i18n 与依赖声明一致性 ----------
node_defs = json.load(open(PKG / "locales/zh/nodeDefs.json", encoding="utf-8"))
check("nodeDefs 已登记", "QG_FaceComparator" in node_defs)
nodes_zh = json.load(open(
    PKG / "translations/zh-CN/Nodes/ComfyUI-QG-Multipack.json", encoding="utf-8"))
check("Nodes 词表已登记", "QG_FaceComparator" in nodes_zh)
req_txt = (PKG / "requirements.txt").read_text(encoding="utf-8")
check("requirements 声明 insightface", "insightface>=" in req_txt)

print(f"\n总计 {ok + fail} 项，通过 {ok}，失败 {fail}")
sys.exit(1 if fail else 0)
