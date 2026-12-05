# -*- coding: utf-8 -*-
"""QG BEN3 抠图节点契约与数值回归测试。

不加载真权重：用 object.__new__ 构造 BEN3Runner 并替换 predict_masks_bhw，
只验证数值后处理（NaN、空批次、背景合成）与节点层契约。

运行：
    <ComfyUI>/python_embeded/python.exe custom_nodes/ComfyUI-QG-Multipack/tests/test_ben3.py
"""
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
COMFY_ROOT = PKG.parent.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(HERE))

import qg_v3_contract  # noqa: E402

_np = 0
_fail = 0


def check(name, cond, info=""):
    global _np, _fail
    _np += 1
    if cond:
        print("PASS", name)
    else:
        _fail += 1
        print("FAIL", name, info)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(PKG / (name + ".py")))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


node = _load("qg_ben3_node")
rt = _load("ben3_runtime")

# ---------------------------------------------------------------------------
# 一、节点契约
# ---------------------------------------------------------------------------
check("注册两个节点", set(node.NODE_CLASS_MAPPINGS) == {
    "QG_BEN3RemoveBackground", "QG_BEN3UnloadModels"},
    str(list(node.NODE_CLASS_MAPPINGS)))
check("显示名中文", node.NODE_DISPLAY_NAME_MAPPINGS[
    "QG_BEN3RemoveBackground"] == "QG BEN3 抠图")
check("去背景节点返回 IMAGE + MASK",
      qg_v3_contract.outputs_of(node.QGBEN3RemoveBackground)[0] == ("IMAGE", "MASK"))
check("释放显存节点是输出节点",
      node.QGBEN3UnloadModels.GET_SCHEMA().is_output_node is True)

spec_in = qg_v3_contract.inputs_v1(node.QGBEN3RemoveBackground)["required"]
params = list(inspect.signature(node.QGBEN3RemoveBackground.run).parameters)
check("输入名与 run 签名逐项一致", list(spec_in) == params[1:], "%s / %s" % (list(spec_in), params))
check("输入 tooltip 全中文", all(
    isinstance(v[1].get("tooltip"), str) and any("\u4e00" <= c <= "\u9fff" for c in v[1]["tooltip"])
    for v in spec_in.values()))
check("精度档位一致", spec_in["precision"][0] == ["auto", "fp16", "bf16", "fp32"])
check("背景档位一致", spec_in["background"][0] == [
    "transparent", "black", "white", "green", "custom"])
check("分辨率范围", spec_in["image_size"][1]["min"] == 256
      and spec_in["image_size"][1]["max"] == 2048
      and spec_in["image_size"][1]["step"] == 16)
check("auto 预设在下拉里", sum(x.startswith("auto:") for x in spec_in["model_name"][0]) == 3)
check("英文 description 全 ASCII", all(
    c.isascii() for c in node.QGBEN3RemoveBackground.DESCRIPTION))

# ---------------------------------------------------------------------------
# 二、词表一致性
# ---------------------------------------------------------------------------
nd = json.load(open(PKG / "locales/zh/nodeDefs.json", encoding="utf-8"))
tr = json.load(open(PKG / "translations/zh-CN/Nodes/ComfyUI-QG-Multipack.json", encoding="utf-8"))
check("两份词表节点数 32", len(nd) == len(tr) == 32, "%d/%d" % (len(nd), len(tr)))
for key in ("QG_BEN3RemoveBackground", "QG_BEN3UnloadModels"):
    check(key + " 两份词表都有", key in nd and key in tr)
    check(key + " 输入名齐全", set(nd[key]["inputs"]) == set(tr[key]["inputs"]))
    check(key + " 无恒等翻译", all(
        name != v.get("name", "") for name, v in nd[key]["inputs"].items()))
check("精度选项中文", nd["QG_BEN3RemoveBackground"]["inputs"]["precision"]["options"]["fp16"] != "fp16")
check("背景选项中文", nd["QG_BEN3RemoveBackground"]["inputs"]["background"]["options"]["green"] != "green")
check("遮罩输出中文名", nd["QG_BEN3RemoveBackground"]["outputs"]["1"]["name"] == "遮罩")
readme = (PKG / "README.md").read_text(encoding="utf-8")
check("README 覆盖节点数 32", "覆盖全部 32 个节点" in readme)

# ---------------------------------------------------------------------------
# 三、运行时数值分支（stub 推理，不加载权重）
# ---------------------------------------------------------------------------
check("CPU 精度固定 fp32", rt.resolve_precision("fp16", torch.device("cpu")).model_dtype == torch.float32)
check("fp32 不开 autocast", rt.resolve_precision("fp32", torch.device("cpu")).use_autocast is False)
check("透明背景解析为 None", rt.parse_background_color("transparent", "") is None)
check("自定义背景解析", rt.parse_background_color("custom", "#00FF00") == (0.0, 1.0, 0.0))
try:
    rt.parse_background_color("custom", "#ZZZZZZ")
    bad_color = False
except ValueError:
    bad_color = True
check("非法十六进制报错", bad_color)


def make_runner(mask):
    """跳过 __init__，只保留 remove_background 需要的属性。"""
    runner = object.__new__(rt.BEN3Runner)
    runner.device = torch.device("cpu")
    runner.predict_masks_bhw = lambda chunk: mask[:chunk.shape[0]].clone()
    return runner


# NaN 遮罩：clamp 拦不住，必须靠 nan_to_num 变成 0
img = torch.rand(2, 8, 8, 3)
m = torch.full((2, 8, 8), float("nan"))
m[0, 0, 0] = 0.75
out, mask = make_runner(m).remove_background(img, batch_size=2, background="transparent")
check("输出无 NaN（图像）", bool(torch.isfinite(out).all()))
check("输出无 NaN（遮罩）", bool(torch.isfinite(mask).all()))
check("遮罩落在 0..1", float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0)
check("RGBA 四通道", tuple(out.shape) == (2, 8, 8, 4))

# 空批次是常态，不能 torch.cat 空列表
empty = torch.zeros(0, 6, 7, 3)
out0, mask0 = make_runner(torch.zeros(1, 6, 7)).remove_background(empty, batch_size=4)
check("空批次图像形状", tuple(out0.shape) == (0, 6, 7, 4))
check("空批次遮罩形状", tuple(mask0.shape) == (0, 6, 7))
out0b, _ = make_runner(torch.zeros(1, 6, 7)).remove_background(
    empty, batch_size=4, background="green")
check("空批次纯色背景仍三通道", tuple(out0b.shape) == (0, 6, 7, 3))

# 批次分块与反转
img3 = torch.rand(3, 4, 4, 3)
base = torch.full((3, 4, 4), 0.8)
out3, mask3 = make_runner(base).remove_background(img3, batch_size=1, background="white")
inv3, imask3 = make_runner(base).remove_background(img3, batch_size=2, invert_mask=True)
check("分块不改变数量", tuple(mask3.shape) == (3, 4, 4))
check("纯色背景输出三通道", tuple(out3.shape) == (3, 4, 4, 3))
check("反转遮罩", torch.allclose(mask3, 1.0 - imask3, atol=1e-6))

# on_chunk_start 回调应逐块触发，可用于 ComfyUI 的取消检查
seen = []
make_runner(base).remove_background(
    img3, batch_size=1, on_chunk_start=lambda s, t: seen.append((s, t)))
check("分块回调次数", seen == [(0, 3), (1, 3), (2, 3)], str(seen))

# ---------------------------------------------------------------------------
# 四、节点层转发（stub 掉 _get_runner，验证参数与显存清理）
# ---------------------------------------------------------------------------
original_get_runner = node._get_runner
original_empty_cache = node._empty_cache
called = {}
stub = make_runner(torch.full((2, 4, 4), 0.5))
node._get_runner = lambda *a, **kw: stub
node._empty_cache = lambda: called.update(empty=True)
try:
    result = node.QGBEN3RemoveBackground().run(
        torch.rand(2, 4, 4, 3), model_name="auto: PramaLLC/BEN3 (ben3.pth)",
        image_size=512, batch_size=2, keep_model_loaded=False)
    check("节点层返回两路", len(result) == 2 and tuple(result[1].shape) == (2, 4, 4))
    check("keep_model_loaded=False 触发清理", called.get("empty") is True)
finally:
    node._get_runner = original_get_runner
    node._empty_cache = original_empty_cache

# ---------------------------------------------------------------------------
# 五、释放显存集成：主节点 keep_model_loaded=False  ==  独立释放节点
# ---------------------------------------------------------------------------
class _FakeRunner:
    """只记录 to() 调用，不依赖真实模型权重。"""

    def __init__(self, tag):
        self.tag = tag
        self.moved_to = []

    def to(self, device):
        self.moved_to.append(str(device))


class _BadRunner:
    """模拟单个 runner 卸载失败，验证不影响其余实例与缓存清理。"""

    def __init__(self):
        self.moved_to = []

    def to(self, device):
        raise RuntimeError("mock unload failure")


_orig_empty_cache_2 = node._empty_cache
_orig_get_runner_2 = node._get_runner
_orig_cache_2 = node._MODEL_CACHE
try:
    node._get_runner = lambda *a, **kw: make_runner(torch.full((1, 4, 4), 0.5))
    node._empty_cache = lambda: called.update(empty2=True)

    # 主节点关掉「保留模型显存」：应清空全部缓存 + 所有 runner 移 CPU + 清显存
    node._MODEL_CACHE = __import__("collections").OrderedDict()
    r1, r2 = _FakeRunner("r1"), _FakeRunner("r2")
    node._MODEL_CACHE["a"] = r1
    node._MODEL_CACHE["b"] = r2
    called["empty2"] = False
    node.QGBEN3RemoveBackground().run(
        torch.rand(1, 4, 4, 3), keep_model_loaded=False)
    check("主节点关开关清空全部缓存", len(node._MODEL_CACHE) == 0,
          str(list(node._MODEL_CACHE)))
    check("主节点关开关卸载全部 runner",
          all(any("cpu" in str(d) for d in r.moved_to) for r in (r1, r2)),
          "%s / %s" % (r1.moved_to, r2.moved_to))
    check("主节点关开关清显存", called.get("empty2") is True)

    # 独立释放节点：行为应与主节点完全一致
    r3 = _FakeRunner("r3")
    node._MODEL_CACHE["c"] = r3
    called["empty2"] = False
    check("独立节点返回空元组", node.QGBEN3UnloadModels().run() == ())
    check("独立节点清空全部缓存", len(node._MODEL_CACHE) == 0)
    check("独立节点卸载 runner", any("cpu" in str(d) for d in r3.moved_to),
          str(r3.moved_to))
    check("独立节点清显存", called.get("empty2") is True)

    # 保留开关打开：当前行为不变，缓存不动
    r4 = _FakeRunner("r4")
    node._MODEL_CACHE["d"] = r4
    called["empty2"] = False
    node.QGBEN3RemoveBackground().run(
        torch.rand(1, 4, 4, 3), keep_model_loaded=True)
    check("保留开关不清空缓存", len(node._MODEL_CACHE) == 1)
    check("保留开关不移 CPU", not r4.moved_to, str(r4.moved_to))
    check("保留开关不清显存", called.get("empty2") is False)

    # 单个 runner 卸载失败：不影响其余 runner，仍清空缓存并清显存
    bad, good = _BadRunner(), _FakeRunner("good")
    node._MODEL_CACHE["bad"] = bad
    node._MODEL_CACHE["good"] = good
    called["empty2"] = False
    node._unload_all_models()
    check("卸载失败不影响其余 runner",
          any("cpu" in str(d) for d in good.moved_to), str(good.moved_to))
    check("卸载失败仍清空缓存", len(node._MODEL_CACHE) == 0)
    check("卸载失败仍清显存", called.get("empty2") is True)
finally:
    node._MODEL_CACHE = _orig_cache_2
    node._empty_cache = _orig_empty_cache_2
    node._get_runner = _orig_get_runner_2

print("TOTAL %d / FAIL %d" % (_np, _fail))
sys.exit(1 if _fail else 0)
