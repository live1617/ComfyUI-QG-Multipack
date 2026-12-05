# -*- coding: utf-8 -*-
"""2026-12-05 全节点 bug 排查后 12 项修复的回归测试。

每项都针对一个具体根因，不依赖真实模型 / 网络 / API Key：
  #1  RGBA 图像未裁 alpha 导致 YOLO/SAM 通道数崩
  #2  RGBA 透明区被直接丢掉变成黑块
  #3  面部对齐多帧输入静默坍缩成 1 帧
  #4  百度数字 error_code 被当成成功
  #5  dpi 换算无尺寸上限导致 OOM
  #6  人像抠图兜底分支 hd 输出没放大
  #7  翻译接口 content=null 变成字符串 "None" 并进缓存
  #8  Qwen 输出 rewritten_prompt=null 绕过空值校验
  #9  LUT 缓存键不含路径，缺文件后永久缓存 None
  #10 SSE chunk 的 choices=[] 触发 IndexError
  #11 非 JSON Content-Type 的整包响应降级失败
  #12 模型路径解析未 realpath，符号链接可逃逸候选根

运行：python_embeded/python.exe tests/test_bugfix_20261205.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)

import qg_v3_contract  # noqa: E402  - 提供 comfy_api 桩


def load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(PKG, filename), submodule_search_locations=[PKG])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SD = load("bf_simseg", "qg_simple_seg_detector.py")
MPS = load("bf_multisheet", "qg_multi_photo_sheet.py")
FA = load("bf_facealign", "face_align_node.py")
API = load("bf_apiservice", "qg_api_service.py")
PS = load("bf_photosheet", "photo_sheet_node.py")
PM = load("bf_portraitmatte", "portrait_matte_node.py")
TC = load("bf_translatecore", "translate_core.py")
QR = load("bf_qwenruntime", "qwen_prompt_optimizer_runtime.py")
MP = load("bf_matteprofile", "_matte_pipeline.py")
MS = load("bf_modelscan", "qg_model_scan.py")

ok = 0
fail = 0


def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1
        print("PASS", name)
    else:
        fail += 1
        print("FAIL", name, extra)


print("== #1 RGBA → 3 通道 ==")
rgba = np.zeros((1, 5, 6, 4), np.float32)
rgba[..., 0] = 1.0
rgba[..., 3] = 0.5
arr = SD._to_uint8_rgb(rgba)
check("RGBA 裁成 3 通道", arr.shape == (5, 6, 3), str(arr.shape))
check("RGBA 前三通道保留", int(arr[0, 0, 0]) == 255, str(arr[0, 0]))


class _CaptureDet:
    def __init__(self):
        self.shape = None

    def detect(self, image, conf):
        self.shape = image.shape
        return []


cap = _CaptureDet()
SD.QGSimpleSegDetector().detect(
    cap, rgba, 0.6, 0, 3.0, 10, 0.5, 0, 0, 0.0, 0, None)
check("YOLO 收到 3 通道 BGR", cap.shape == (5, 6, 3), str(cap.shape))

print("== #2 RGBA 透明区合成纸色 ==")
frame = torch.zeros((5, 6, 4), dtype=torch.float32)  # 全透明，RGB 全 0
pil = MPS._to_pil(frame)
check("透明帧保留 RGBA", pil.mode == "RGBA", pil.mode)
plan = MPS.plan_multi_sheet(1, 1.0, 4.0, 4.0, 300, 0.0, 0.0, 1)
sheet = MPS.render_multi_sheet([pil], plan, bg_color="#FF0000")
center = sheet.getpixel((sheet.width // 2, sheet.height // 2))
check("透明区合成纸色非黑块",
      center[0] > 200 and center[1] < 60 and center[2] < 60, str(center))

print("== #3 面部对齐多帧明确拒绝 ==")
batch = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
try:
    FA.QGFaceAlign().align(batch, 0.3, True, "border_color")
    check("多帧 target 报中文错", False, "没有抛错")
except ValueError as exc:
    check("多帧 target 报中文错", "2 帧" in str(exc) and "批次拆分" in str(exc), str(exc))

print("== #4 百度数字错误码 ==")
check("数字码 52003 识别", API._error_code({"error_code": 52003}) == "52003")
check("字符串码仍识别", API._error_code({"error_code": "54001"}) == "54001")
check("浮点整数码归一", API._error_code({"error_code": 54003.0}) == "54003")
check("None 码忽略", API._error_code({"error_code": None}) is None)
check("bool 码忽略", API._error_code({"error_code": True}) is None)

print("== #5 dpi 换算尺寸上限 ==")
photo = Image.new("RGB", (100, 100), "white")
scaled, note = PS.rescale_for_dpi(photo, 1, 3000)
check("极端 dpi 夹到 16384", max(scaled.size) <= 16384, str(scaled.size))
check("换算 note 保留原尺寸", note is not None and note[0] == 100, str(note))

print("== #6 抠图兜底分支 hd 放大 ==")
spec = {"out_w": 200, "out_h": 300, "dpi": 300,
        "bg_mode": "pure", "bg_color": "blue"}
_orig_detect = PM.detect
PM.detect = lambda rgb, pick="center", confidence=None: None
try:
    out, mask, hd = PM.QGPortraitMatte()._execute_impl(
        torch.rand(1, 48, 48, 3), "none", True, False, True,
        0.667, 0.06, 0, 0, 0, 0, 0, spec)
    check("没脸分支成品仍是目标尺寸",
          out.shape[1] == 300 and out.shape[2] == 200, str(out.shape))
    check("没脸分支 hd 长边 >=600",
          max(hd.shape[1], hd.shape[2]) >= 600, str(hd.shape))
finally:
    PM.detect = _orig_detect

print("== #7 翻译 content=null ==")
class _RespNull:
    headers = {"Content-Type": "application/json"}

    def read(self):
        return json.dumps({"choices": [{
            "message": {"content": None}, "finish_reason": "stop"}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _OpenerNull:
    def open(self, request, timeout=None):
        return _RespNull()


_orig_build = TC.urllib.request.build_opener
TC.urllib.request.build_opener = lambda *a, **k: _OpenerNull()
try:
    try:
        TC.call_api("https://example.test/v1/chat/completions", "k", "m",
                    [{"role": "user", "content": "hi"}])
        check("content=null 报中文错", False, "没有抛错")
    except RuntimeError as exc:
        check("content=null 报中文错", "null" in str(exc), str(exc))
finally:
    TC.urllib.request.build_opener = _orig_build

print("== #8 rewritten_prompt=null ==")
try:
    QR._normalize_result({"rewritten_prompt": None, "wh_ratio": None}, False)
    check("null 提示词被空值校验拦下", False, "没有抛错")
except ValueError:
    check("null 提示词被空值校验拦下", True)

print("== #9 LUT 缓存键 ==")
_tmp_lut = tempfile.mkdtemp(prefix="qg_bugfix_lut_")
_lut_path = os.path.join(_tmp_lut, "lut.png")
MP._LUT["key"], MP._LUT["table"] = None, None
check("缺 LUT 返回 None", MP.load_lut(_lut_path) is None)
Image.new("RGB", (512, 512), (128, 128, 128)).save(_lut_path)
_table = MP.load_lut(_lut_path)
check("补上 LUT 后能读到",
      _table is not None and _table.shape == (256, 256, 256, 3),
      str(None if _table is None else _table.shape))

print("== #10 SSE choices=[] ==")
class _FakeLLM:
    def create_chat_completion(self, messages, stream=False, **kwargs):
        assert stream is True
        yield {"choices": []}
        yield {"choices": [{"delta": {"content": "ok"}}]}


_fake = _FakeLLM()
_result = QR._chat_completion_with_interrupt(
    _fake, {"messages": [{"role": "user", "content": "hi"}]})
check("空 choices chunk 不打断流",
      _result["choices"][0]["message"]["content"] == "ok", str(_result))

print("== #11 非 JSON Content-Type 整包降级 ==")
class _RespPlain:
    headers = {"Content-Type": "text/plain; charset=utf-8"}

    def read(self):
        return json.dumps({"choices": [{
            "message": {"content": "hello"}}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _OpenerPlain:
    def open(self, request, timeout=None):
        return _RespPlain()


_orig_build2 = API.urllib.request.build_opener
API.urllib.request.build_opener = lambda *a, **k: _OpenerPlain()
try:
    got = API.post_stream(
        {"endpoint": "https://example.test/v1/chat/completions", "credential": ""},
        {"messages": []})
    check("text/plain 整包 JSON 能取到文本", got == "hello", repr(got))
finally:
    API.urllib.request.build_opener = _orig_build2

print("== #12 符号链接逃逸 ==")
_tmp_scan = tempfile.mkdtemp(prefix="qg_bugfix_scan_")
_root = os.path.join(_tmp_scan, "root")
os.makedirs(_root)
_outside = os.path.join(_tmp_scan, "outside.pt")
with open(_outside, "wb") as fh:
    fh.write(b"x")
_normal = os.path.join(_root, "normal.pt")
with open(_normal, "wb") as fh:
    fh.write(b"x")
check("正常权重仍解析", MS.resolve_in_roots(["normal.pt"], [_root]) == _normal)
_link = os.path.join(_root, "evil.pt")
try:
    os.symlink(_outside, _link)
except OSError:
    # Windows 普通账号没有 SeCreateSymbolicLink 权限；目录 junction（mklink /J）
    # 不需要管理员，同样能让解析结果跳出候选根，用它验证 realpath 防护。
    _outside_dir = os.path.join(_tmp_scan, "outside_dir")
    os.makedirs(_outside_dir, exist_ok=True)
    with open(os.path.join(_outside_dir, "evil.pt"), "wb") as fh:
        fh.write(b"x")
    _link_dir = os.path.join(_root, "linked")
    _lr = subprocess.run(
        ["cmd", "/c", "mklink", "/J", _link_dir, _outside_dir],
        capture_output=True, text=True)
    if _lr.returncode == 0:
        check("指向库外的 junction 被拒",
              MS.resolve_in_roots(["linked/evil.pt"], [_root]) is None,
              _lr.stderr[:200])
    else:
        print("SKIP 无法创建软链或 junction（系统权限）：%s" % _lr.stderr[:200])
else:
    check("指向库外的软链被拒",
          MS.resolve_in_roots(["evil.pt"], [_root]) is None)

print("TOTAL ok=%d fail=%d" % (ok, fail))
sys.exit(1 if fail else 0)
