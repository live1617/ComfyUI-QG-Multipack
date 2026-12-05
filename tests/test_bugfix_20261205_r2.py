# -*- coding: utf-8 -*-
"""2026-12-05 复核轮新发现 7 项 bug 的回归测试。

不依赖真实模型 / 网络 / API Key，每项针对一个具体根因：
  #1  QG_MaskByName 空批次 + "empty mask" 时 torch.stack([]) 崩溃
  #2  QG_FaceRectify 对 RGBA（4 通道）静默失效、混批 np.stack 崩
  #3  下载停滞放弃后后台线程恢复会覆盖目标文件
  #4  Qwen _prepare_unload_mode 签名漏 context_size 跳过显存腾挪
  #5  Google 翻译单行切分后片段间凭空插入换行
  #6  ONNX session 缓存键只含 mtime、字典无上限
  #7  QG_FaceAlign 参考图多帧静默取首帧

运行：python_embeded/python.exe tests/test_bugfix_20261205_r2.py
"""
import importlib.util
import os
import sys
import tempfile
import threading
import time
import types

import numpy as np
import torch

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


MB = load("r2_maskbyname", "mask_by_name_node.py")
MH = load("r2_maskhelpers", "mask_by_name_helpers.py")
FR = load("r2_facerectify", "face_rectify_node.py")
DL = load("r2_modeldownload", "_model_download.py")
QR = load("r2_qwenruntime", "qwen_prompt_optimizer_runtime.py")
GT = load("r2_googletranslate", "qg_google_translate.py")
MM = load("r2_mattemodels", "_matte_models.py")
FA = load("r2_facealign", "face_align_node.py")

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


print("== #1 空批次 + empty mask ==")


class _FakeSAM:
    def load(self, *a, **k):
        return "fake"


def _fake_detect(self, model, clip, image, name, threshold):
    h, w = int(image.shape[1]), int(image.shape[2])
    return (torch.zeros((0, h, w)), [], [])


_orig_load = MB._load_sam3
_orig_detect = MB.QGMaskByName._detect
MB._load_sam3 = lambda ckpt: ("fake", "fake")
MB.QGMaskByName._detect = _fake_detect
try:
    MB.clean_name = lambda x: str(x).strip()
    _node = MB.QGMaskByName()
    out = _node._execute_impl(
        torch.zeros((0, 8, 8, 3)), "fake.pt", "cat", "all", 0, 0,
        "empty mask", preview=False)
    mask, cut, found = out["result"]
    check("0 帧返回 [0,H,W] 空遮罩", tuple(mask.shape) == (0, 8, 8), str(mask.shape))
    check("cut_out 仍是 0 帧 RGBA", tuple(cut.shape) == (0, 8, 8, 4), str(cut.shape))
    check("found=0", found == 0)
    check("空批次不产出预览", out["ui"] == {})
    # 换成"报错"口径仍应抛中文错，不能被空批次分支吞掉
    try:
        _node._execute_impl(
            torch.zeros((0, 8, 8, 3)), "fake.pt", "cat", "all", 0, 0,
            "keep original", preview=False)
        check("非 empty mask 仍报错", False)
    except RuntimeError:
        check("非 empty mask 仍报错", True)
finally:
    MB._load_sam3 = _orig_load
    MB.QGMaskByName._detect = _orig_detect


print("== #2 FaceRectify RGBA 3 通道归一 ==")
# 用假 dlib/检测让矫正走完整路径：RGBA 4 通道帧若未裁 alpha，
# cv2.COLOR_RGB2BGR 会抛 cv2.error 被吞，整帧静默直通。
_orig_get_dlib = FR._get_dlib
_orig_find = FR._find_upright


def _fake_get_dlib():
    return object(), object()


def _fake_find_upright(img, predictor, detector):
    # 返回不旋转、不翻转：输出应与输入同尺寸，但已走完 cv2 转换
    return img, 0, None


FR._get_dlib = _fake_get_dlib
FR._find_upright = _fake_find_upright
try:
    rgba = torch.zeros((2, 12, 12, 4), dtype=torch.float32)
    rgba[..., :3] = 0.5
    rgba[..., 3] = 0.3
    res = FR.QGFaceRectify().rectify(rgba, True, 2)[0]
    check("RGBA 输出仍为 3 通道", int(res.shape[-1]) == 3, str(res.shape))
    check("RGBA 批次未被坍缩", int(res.shape[0]) == 2, str(res.shape))
    # 3 通道帧与 4 通道帧走同一段逻辑，输出通道数必须一致，
    # 否则混批时 np.stack 会因维度不同崩。
    rgb = torch.zeros((2, 12, 12, 3), dtype=torch.float32)
    rgb[..., :] = 0.5
    res_rgb = FR.QGFaceRectify().rectify(rgb, True, 2)[0]
    check("3 通道与 RGBA 输出同通道数",
          int(res_rgb.shape[-1]) == int(res.shape[-1]),
          "%s vs %s" % (res_rgb.shape, res.shape))
finally:
    FR._get_dlib = _orig_get_dlib
    FR._find_upright = _orig_find


print("== #3 下载放弃后不覆盖目标 ==")
_tmp_dl = tempfile.mkdtemp(prefix="r2_dl_")
dest = os.path.join(_tmp_dl, "model.onnx")
with open(dest, "wb") as fh:
    fh.write(b"USER_PUT_HERE")


class _StalledResponse:
    """先吐一点数据，然后长时间不增长；close 后解除阻塞。"""

    def __init__(self):
        self.sent = False
        self.closed = threading.Event()

    def read(self, n):
        if not self.sent:
            self.sent = True
            return b"x" * 16
        self.closed.wait(timeout=6)
        return b"y" * 16

    def close(self):
        self.closed.set()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


_resp = _StalledResponse()
DL.urllib.request.urlopen = lambda req, timeout: _resp
_t0 = time.time()
_errored = False
try:
    DL.http_download("http://example.invalid/model.onnx", dest,
                     stall_seconds=1, min_bytes=None)
except RuntimeError:
    _errored = True
check("停滞 1s 抛 RuntimeError", _errored)
# 看门狗是 5s 一轮轮询，1s 阈值下最快也要等下一轮；只断言不会久拖
check("放弃不超 8s", time.time() - _t0 < 8, "%.1fs" % (time.time() - _t0))
# 等后台线程彻底退出，确认它没有把新内容覆盖到用户放的文件上
time.sleep(0.3)
with open(dest, "rb") as fh:
    check("目标文件未被后台线程覆盖", fh.read() == b"USER_PUT_HERE")


print("== #4 Qwen 签名含 context_size ==")
# 只验证签名比较逻辑：构造"同模型同 mmproj 但 context 变化"，
# 修复前会提前 return，修复后应继续走显存腾挪判断。
_calls = {"release": 0}


def _fake_release_cache():
    _calls["release"] += 1


_RT = QR.QwenImageRuntime
_orig_sig = _RT._signature
_orig_llm = _RT._llm
_orig_mem = _RT._memory_snapshot
_orig_est = _RT._estimated_model_memory
_orig_unload = _RT._unload_other_comfy_models
_orig_rcache = _RT._release_cuda_cache
try:
    _RT._release_cuda_cache = classmethod(lambda cls: _calls.update(
        release=_calls.get("release", 0) + 1))
    _RT._memory_snapshot = classmethod(lambda cls: (1024 ** 3, 0))
    _RT._estimated_model_memory = classmethod(lambda cls, m, mm: 10 ** 9)
    _RT._unload_other_comfy_models = classmethod(
        lambda cls: _calls.update(unload=1))
    _RT._llm = object()
    _RT._signature = (os.path.abspath("m.gguf"), "", 8192)
    # 用「运行前后自动卸载」模式：只要没提前 return 就必然腾挪。
    # 相同 context：签名一致，应提前 return，不触发显存腾挪。
    _calls["unload"] = 0
    _RT._prepare_unload_mode("运行前后自动卸载", "m.gguf", None, 8192)
    check("同 context 不腾挪", _calls.get("unload", 0) == 0)
    # context 变化：签名不同，应继续走腾挪判断。修复前只比前两项会
    # 误判为同模型而提前 return，这一步会失败。
    _RT._prepare_unload_mode("运行前后自动卸载", "m.gguf", None, 32768)
    check("context 变化触发腾挪判断", _calls.get("unload", 0) == 1,
          str(_calls))
finally:
    _RT._signature = _orig_sig
    _RT._llm = _orig_llm
    _RT._memory_snapshot = _orig_mem
    _RT._estimated_model_memory = _orig_est
    _RT._unload_other_comfy_models = _orig_unload
    _RT._release_cuda_cache = _orig_rcache


print("== #5 Google 单行切分不插入换行 ==")
_one = "句子。" * 60  # 单行，标点密集，会被切成多片
_chunks, _seps = GT.split_chunks(_one, limit=50, with_separators=True)
check("单行切多片", len(_chunks) > 1)
check("同一行内切点分隔符为空", all(s == "" for s in _seps), str(_seps))
check("按原分隔符拼回等于原文", "".join(
    [c + (s if i < len(_seps) else "") for i, (c, s) in enumerate(
        zip(_chunks, _seps + [""]))]) == _one)
_multi = "\n".join("line%d %s" % (i, "x" * 40) for i in range(20))
_mc, _ms = GT.split_chunks(_multi, limit=100, with_separators=True)
check("跨行分隔符为 \\n", "\n" in _ms, str(_ms[:5]))
check("多行按原分隔符拼回等于原文", "".join(
    [c + (s if i < len(_ms) else "") for i, (c, s) in enumerate(
        zip(_mc, _ms + [""]))]) == _multi)
check("短文 with_separators 返回单段空 seps",
      GT.split_chunks("short", with_separators=True) == (["short"], []))


print("== #6 ONNX session 缓存键 ==")
_tmp_mm = tempfile.mkdtemp(prefix="r2_mm_")
_mpath = os.path.join(_tmp_mm, "m.onnx")
with open(_mpath, "wb") as fh:
    fh.write(b"x" * 32)
# 用假 ort，避免真加载模型；只验证键与淘汰逻辑
_fake_ort = types.SimpleNamespace(
    get_available_providers=lambda: ["CPUExecutionProvider"],
    InferenceSession=lambda path, providers: ("SESSION", path),
)
_orig_ort = MM.ort
_orig_limit = MM._SESSION_LIMIT
try:
    MM.ort = _fake_ort
    MM._SESSIONS.clear()
    MM._SESSION_LIMIT = 6
    MM._session(_mpath)
    _st = os.stat(_mpath)
    _key = (_mpath, _st.st_mtime_ns, _st.st_size)
    check("缓存键含 mtime_ns+size", _key in MM._SESSIONS,
          str(list(MM._SESSIONS)[:1]))
    # 同路径同指纹命中不新建
    MM._session(_mpath)
    check("同指纹命中旧会话", len(MM._SESSIONS) == 1)
    # 改动文件（size 变化）→ 新键；mtime_ns 显式改成不同
    with open(_mpath, "ab") as fh:
        fh.write(b"more")
    os.utime(_mpath, ns=(_st.st_atime_ns, _st.st_mtime_ns + 10 ** 9))
    MM._session(_mpath)
    check("文件变化后新建会话", len(MM._SESSIONS) == 2,
          str(len(MM._SESSIONS)))
    # 上限淘汰：设成 2，再建第三个应淘汰最早的
    MM._SESSION_LIMIT = 2
    _p2 = os.path.join(_tmp_mm, "m2.onnx")
    with open(_p2, "wb") as fh:
        fh.write(b"y")
    MM._session(_p2)
    check("超限淘汰最早会话", len(MM._SESSIONS) == 2,
          str(len(MM._SESSIONS)))
finally:
    MM.ort = _orig_ort
    MM._SESSION_LIMIT = _orig_limit
    MM._SESSIONS.clear()


print("== #7 FaceAlign 参考图多帧 ==")
_orig_detect = FA._face_helpers.detect
FA._face_helpers.detect = lambda rgb, mode, conf: None
try:
    _target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    _ref2 = torch.zeros((2, 8, 8, 3), dtype=torch.float32)
    try:
        FA.QGFaceAlign().align(_target, 0.5, True, "border_color", _ref2)
        check("参考图多帧被拒", False)
    except ValueError as exc:
        check("参考图多帧被拒", "参考图" in str(exc), str(exc))
    # 单帧参考图仍可走通（无脸时按摆平分支返回）
    _ref1 = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    _res = FA.QGFaceAlign().align(_target, 0.5, False, "border_color", _ref1)[0]
    check("单帧参考图仍正常", tuple(_res.shape) == (1, 8, 8, 3), str(_res.shape))
finally:
    FA._face_helpers.detect = _orig_detect


print("TOTAL ok=%d fail=%d" % (ok, fail))
sys.exit(1 if fail else 0)
