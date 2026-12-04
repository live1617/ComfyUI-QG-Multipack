# -*- coding: utf-8 -*-
"""AST 覆盖哨兵：阻止 V3 迁移后检查工具「静默全绿」。

原理：包里若干检查脚本靠 AST 扫源码中的 ``INPUT_TYPES`` / ``RETURN_TYPES``
等 V1 声明。节点改成 V3 后这些声明消失，脚本会跳过整组检查却照样退出 0。
本哨兵在生产代码中出现第一个 V3 类时，逐条点名尚未适配的工具并报红；
全 V1 阶段只打印台账、退出 0。

用法：
    python tests/test_v3_ast_sentinel.py              # 常规门禁
    python tests/test_v3_ast_sentinel.py --strict     # 严格模式（口径相同）
    python tests/test_v3_ast_sentinel.py --selftest   # 负例自检
"""
import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

# 台账：2026-12-04 全量 grep 确认的 AST 扫描型检查工具。
# 新增这类工具时必须同步登记，否则哨兵点不到它。
# 分两层（批 1 按手册「哨兵分层门禁」收口）：
#   declaration —— AST 扫本包节点的 V1 声明，V3 化后必须切到统一契约层，
#                  否则会静默跳过整组检查，必须出现 ADAPTER_MARKERS 之一；
#   context     —— AST 扫的是上游 GPL 参考源码或违禁调用，本包 V3 化对它
#                  无感，但必须留下「V3 无感」评估标记，防止连评估都没做。
AST_TOOLS = [
    ("tests/test_ben3.py", "BEN3 抠图节点契约与数值回归", "declaration"),
    ("tests/test_face_align.py", "面部对齐节点契约与几何", "declaration"),
    ("tests/test_google_translate.py", "谷歌翻译语言表/分片/节点契约", "declaration"),
    ("tests/test_face_tilt_roll.py", "证件照倾斜与中文标签", "declaration"),
    ("tests/test_id_photo_crop_alpha.py", "证件照裁剪 RGBA 与输出槽契约", "declaration"),
    ("tests/test_id_photo_crop_pad.py", "证件照裁剪补边与节点契约", "declaration"),
    ("tests/test_id_photo_params_color.py", "证件照参数输出槽与取色", "declaration"),
    ("tests/test_id_photo_size_picker.py", "尺寸选择槽位与后端连线实测", "declaration"),
    ("tests/test_id_photo_outfit.py", "服装节点契约/扫描与前端一致性", "declaration"),
    ("tests/test_id_photo_prompt.py", "上游参考对照与提示词节点契约", "declaration"),
    ("tests/test_mask_top_expand.py", "头顶遮罩节点契约与几何", "declaration"),
    ("tests/test_marriage_cloth.py", "结婚服装扫描/尺寸与节点契约", "declaration"),
    ("tests/test_multi_photo_sheet.py", "多人拼版几何/渲染与节点契约", "declaration"),
    ("tests/test_p2_node_coverage.py", "本包后端模块注册与声明契约", "declaration"),
    ("tests/test_photo_sheet_mixed.py", "上游版式对照与拼版契约", "declaration"),
    ("tests/test_qg_mask_to_seg.py", "遮罩到 Seg 节点契约与连通域", "declaration"),
    ("tests/test_qg_simple_seg_detector.py", "简易 Seg 三件套契约与检测", "declaration"),
    ("tests/test_qwen_text_encode.py", "Qwen 编码/还原上游对照与节点契约", "declaration"),
    ("tests/test_registry_compliance.py", "Registry 违禁调用与元数据检查", "context"),
    ("tests/test_remove_background_v2.py", "移除背景 V2 契约与数值回归", "declaration"),
]

# 适配标记：declaration 类工具源码出现任一标记才算已切到统一契约层。
ADAPTER_MARKERS = ("qg_v3_contract", "GET_NODE_INFO_V1", "define_schema")
# 评估标记：context 类工具源码出现任一标记才算已评估过 V3 影响。
CONTEXT_MARKERS = ("V3 无感", "V3无感", "v3-insensitive")

# 假 V3 源码，仅用于负例自检，不落盘。
SAMPLE_V3 = '''
from comfy_api.latest import io
class ProbeNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="ProbeNode", inputs=[], outputs=[])
    @classmethod
    def execute(cls):
        return io.NodeOutput()
'''
SAMPLE_V1 = '''
class ProbeNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}
    RETURN_TYPES = ()
    FUNCTION = "execute"
    def execute(self):
        return ()
'''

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


def v3_class_names(src):
    """返回源码里继承 io.ComfyNode / ComfyNode / ComfyExtension 的类名。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            try:
                text = ast.unparse(base)
            except Exception:
                text = ""
            if text.endswith("ComfyNode") or text.endswith("ComfyExtension"):
                names.append(node.name)
                break
    return names


def adapted(src):
    return any(marker in src for marker in ADAPTER_MARKERS)


def scan_pack():
    hits = []
    for name in sorted(os.listdir(PKG)):
        if not name.endswith(".py") or name.startswith("test_"):
            continue
        path = os.path.join(PKG, name)
        with open(path, encoding="utf-8") as f:
            names = v3_class_names(f.read())
        if names:
            hits.append((name, names))
    return hits


def selftest():
    check("负例：假 V3 源码被识别", v3_class_names(SAMPLE_V3) == ["ProbeNode"],
          str(v3_class_names(SAMPLE_V3)))
    check("负例：假 V1 源码不误报", v3_class_names(SAMPLE_V1) == [],
          str(v3_class_names(SAMPLE_V1)))
    check("负例：未适配标记能判红", not adapted(SAMPLE_V1))
    check("负例：适配标记能判绿", adapted("import qg_v3_contract\n"))
    check("负例：上下文评估标记能识别",
          any(m in "# V3 无感：只扫参考源码" for m in CONTEXT_MARKERS))
    check("负例：上下文无标记能判红",
          not any(m in "普通源码" for m in CONTEXT_MARKERS))
    print("自检：%d 通过 / %d 失败" % (ok, fail))
    return 1 if fail else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    hits = scan_pack()
    print("AST 工具台账：%d 项" % len(AST_TOOLS))
    for rel, desc, level in AST_TOOLS:
        print("  %s [%s] —— %s" % (rel, level, desc))
    if not hits:
        print("生产代码全 V1：哨兵待命，不报红。")
        return 0

    print("检测到 %d 个生产模块含 V3 类：" % len(hits))
    for name, classes in hits:
        print("  %s: %s" % (name, ", ".join(classes)))
    bad = 0
    for rel, _desc, level in AST_TOOLS:
        path = os.path.join(PKG, rel)
        if not os.path.isfile(path):
            print("FAIL 台账文件缺失", rel)
            bad += 1
            continue
        with open(path, encoding="utf-8") as f:
            src = f.read()
        if level == "declaration":
            if not adapted(src):
                print("FAIL 声明敏感工具未适配 V3（AST 会静默跳过）", rel)
                bad += 1
        elif level == "context":
            if not any(m in src for m in CONTEXT_MARKERS):
                print("FAIL 上下文工具未评估 V3 影响", rel)
                bad += 1
    if bad:
        print("哨兵报红：%d 项工具待适配" % bad)
        return 1
    print("哨兵通过：%d 项工具均已适配或评估" % len(AST_TOOLS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
