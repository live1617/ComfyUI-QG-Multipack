# -*- coding: utf-8 -*-
"""QG_WeddingPreset：婚纱照预设节点回归（合并自 ComfyUI-QG-WeddingPreset v0.1.0）。

覆盖 V3 声明、I/O 契约、四张预设表完整性、路径推导、两种参考模式的
build 全分支、额外要求拼接、fingerprint_inputs，以及 i18n / 前端文件的
一致性。不启动 ComfyUI，图片加载用假加载器注入。

运行：python_embeded\\python.exe tests\\test_wedding_preset.py
"""
import importlib
import json
import pathlib
import sys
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


pkg_name = "_qg_wedding_preset_test_pkg"
if pkg_name not in sys.modules:
    virtual = types.ModuleType(pkg_name)
    virtual.__path__ = [str(PKG)]
    sys.modules[pkg_name] = virtual
m = importlib.import_module(pkg_name + ".wedding_preset_node")

# ---------- 注册契约（V3） ----------
check("单节点注册", list(m.NODE_CLASS_MAPPINGS) == ["QG_WeddingPreset"],
      str(list(m.NODE_CLASS_MAPPINGS)))
check("显示名", m.NODE_DISPLAY_NAME_MAPPINGS["QG_WeddingPreset"] ==
      "QG 婚纱照预设",
      str(m.NODE_DISPLAY_NAME_MAPPINGS["QG_WeddingPreset"]))

info = m.QGWeddingPreset.GET_NODE_INFO_V1()
required = info["input"]["required"]

# ---------- 输入契约 ----------
check("九个输入齐全", len(required) == 9 and list(required) == [
    "参考模式", "合照图", "男士图", "女士图", "地点", "男装", "女装", "动作", "额外要求",
], str(list(required)))
def _combo_options(spec):
    """V3 的 GET_NODE_INFO_V1 把 COMBO 选项放在 meta['options']。"""
    return spec[1].get("options", []) if len(spec) > 1 and isinstance(spec[1], dict) else []

check("参考模式两个选项", _combo_options(required["参考模式"]) == list(m.MODES)
      and len(_combo_options(required["参考模式"])) == 2, str(required["参考模式"]))
check("参考模式默认单张合照", required["参考模式"][1].get("default") == m.MODES[0])
check("三个图片参数是 STRING",
      all(required[k][0] == "STRING" for k in ("合照图", "男士图", "女士图")),
      str([required[k][0] for k in ("合照图", "男士图", "女士图")]))
check("四个预设下拉各 30 条",
      all(len(_combo_options(required[k])) == 30 for k in ("地点", "男装", "女装", "动作")),
      str([len(_combo_options(required[k])) for k in ("地点", "男装", "女装", "动作")]))
check("额外要求 multiline 且默认空",
      required["额外要求"][1].get("multiline") is True
      and required["额外要求"][1].get("default") == "")

# ---------- 输出契约 ----------
check("输出类型四件套", info["output"] == ["STRING", "IMAGE", "IMAGE", "STRING"],
      str(info["output"]))
check("输出名提示词/参考图1/参考图2/负面提示词",
      info["output_name"] == ["提示词", "参考图1", "参考图2", "负面提示词"],
      str(info["output_name"]))

# ---------- 预设表完整性 ----------
for table, label in ((m.LOCATIONS, "地点"), (m.MALE_OUTFITS, "男装"),
                     (m.FEMALE_OUTFITS, "女装"), (m.POSES, "动作")):
    check(f"{label}表各30条", len(table) == 30, str(len(table)))
    ids = [t[0] for t in table]
    check(f"{label}编号01..30连续",
          all(ids[i].split("-")[0] == f"{i+1:02d}" for i in range(len(table))),
          str(ids[:3]))

check("取编号不取描述",
      m._preset_names(m.POSES[:3]) == [t[0] for t in m.POSES[:3]])
check("命中返回对应描述",
      m._preset_lookup(m.POSES, "01-额头相抵闭眼") == m.POSES[0][1])
check("找不到回退第一条",
      m._preset_lookup(m.POSES, "99-不存在") == m.POSES[0][1])

# ---------- 路径推导 ----------
check("输入目录推导非空", bool(m._input_root()))
check("不存在文件名返回 None", m._resolve_input_path("not-exist.png") is None)

# ---------- build 两模式（注入假加载器） ----------
def _fake_load(_filename, _label):
    return torch.rand(1, 16, 16, 3)

m._load_input_tensor = _fake_load

args_single = (m.MODES[0], "a.png", "b.png", "c.png",
               m.LOCATIONS[0][0], m.MALE_OUTFITS[0][0],
               m.FEMALE_OUTFITS[0][0], m.POSES[0][0], "")
prompt, ref1, ref2, neg = m.QGWeddingPreset.execute(*args_single)
check("合照模式 ref2 为 None", ref2 is None, str(type(ref2)))
check("合照模式 ref1 是 tensor", isinstance(ref1, torch.Tensor))
check("合照模式提示词含 image1", "<image1>" in prompt)
check("负面提示词非空", bool(neg))

args_double = (m.MODES[1], "a.png", "b.png", "c.png",
               m.LOCATIONS[0][0], m.MALE_OUTFITS[0][0],
               m.FEMALE_OUTFITS[0][0], m.POSES[0][0], "")
prompt2, ref12, ref22, neg2 = m.QGWeddingPreset.execute(*args_double)
check("双人模式 ref2 是 tensor", isinstance(ref22, torch.Tensor))
check("双人模式提示词含 image2", "<image2>" in prompt2)

# ---------- 额外要求拼接 ----------
prompt3, *_ = m.QGWeddingPreset.execute(
    m.MODES[0], "a.png", "b.png", "c.png",
    m.LOCATIONS[0][0], m.MALE_OUTFITS[0][0],
    m.FEMALE_OUTFITS[0][0], m.POSES[0][0], "新娘戴珍珠耳环")
check("额外要求出现在提示词", "额外要求：新娘戴珍珠耳环" in prompt3)

# ---------- fingerprint_inputs ----------
check("fingerprint 含分隔符",
      "|" in m.QGWeddingPreset.fingerprint_inputs(
          m.MODES[0], "a", "b", "c", "01", "01", "01", "01", ""))

# ---------- i18n 与前端文件一致性 ----------
nd = json.load(open(PKG / "locales/zh/nodeDefs.json", encoding="utf-8"))
zh = json.load(open(PKG / "translations/zh-CN/Nodes/ComfyUI-QG-Multipack.json", encoding="utf-8"))
check("nodeDefs 含新节点", "QG_WeddingPreset" in nd)
check("Nodes 词表含新节点", "QG_WeddingPreset" in zh)
check("nodeDefs 显示名一致",
      nd["QG_WeddingPreset"]["display_name"] ==
      m.NODE_DISPLAY_NAME_MAPPINGS["QG_WeddingPreset"])
check("nodeDefs 输入键对齐", set(nd["QG_WeddingPreset"]["inputs"]) == set(required))
check("nodeDefs 输出为索引键", set(nd["QG_WeddingPreset"]["outputs"]) == {"0", "1", "2", "3"})
check("Nodes 词表 title 正确",
      zh["QG_WeddingPreset"]["title"] == m.NODE_DISPLAY_NAME_MAPPINGS["QG_WeddingPreset"])
# 参数名/输出名本身即中文，Nodes 词表按"禁恒等翻译"规范留空。
check("Nodes inputs 留空（中文参数禁恒等）", not zh["QG_WeddingPreset"].get("inputs"))
check("前端两个 JS 就位",
      (PKG / "web/js/wedding_preset.js").is_file()
      and (PKG / "web/js/hide_widget.js").is_file())

print(f"\n总计 {ok + fail} 项，通过 {ok}，失败 {fail}")
sys.exit(1 if fail else 0)
