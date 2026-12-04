# -*- coding: utf-8 -*-
"""V1 / V3 统一契约读取层（批 0 工具链，不参与生产节点运行）。

口径：
1. V3 侧只认官方 ``GET_NODE_INFO_V1()`` 兼容视图，不自行猜类型映射；
   V1 侧读 ``INPUT_TYPES()`` 与类属性。两侧归一后字段完全一致。
2. COMBO 归一：V1 是 ``[[选项], meta]``，V3 是 ``("COMBO", {options: [...], ...})``。
   统一成 V1 形态，避免下拉检查脚本因形态变化误判。
3. V3 兼容视图的固有差异归一口径（迁移期基准文件不动）：
   - display_name 置空（V1 基准恒空，显示名走 NODE_DISPLAY_NAME_MAPPINGS）；
   - output_tooltips 过滤回填的 None；
   - hidden 剔除 OUTPUT_NODE 自动注入的 prompt / extra_pnginfo；
   - COMBO meta 剔除 V3 独有的 multiselect；
   - STRING meta 仅 V3 侧剔除 V3 自动补的 multiline:false（V1 侧保留）；
   - schema 形态字段（v1/v3）不参与比对。
4. 不加载真实 ComfyUI 服务，只做最小 stub；黄金基准在同一环境生成与比对。

用法：
    python tests/qg_v3_contract.py --snapshot   # 生成基准（迁移前只做一次）
    python tests/qg_v3_contract.py --check      # 与基准比对
    python tests/qg_v3_contract.py --list       # 打印归一化契约摘要
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
BASELINE = os.path.join(HERE, "v3_baseline.json")
sys.path.insert(0, PKG)

_COMFY_ROOT = os.environ.get("QG_COMFY_ROOT") or os.path.abspath(
    os.path.join(PKG, "..", ".."))
if os.path.isdir(_COMFY_ROOT):
    sys.path.insert(0, _COMFY_ROOT)

_TMP = tempfile.mkdtemp(prefix="qg_contract_")
_PACK = None


def _stub(name, **attrs):
    """只在模块缺失时补最小替身，绝不覆盖真实已加载模块。"""
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    if name == "comfy":
        mod.__path__ = []
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _prepare_env():
    if "folder_paths" not in sys.modules:
        try:
            import folder_paths  # noqa: F401
        except ImportError:
            _stub("folder_paths",
                  get_temp_directory=lambda: _TMP,
                  get_filename_list=lambda _name: [],
                  models_dir=lambda: _TMP,
                  folder_names_and_paths={},
                  get_folder_paths=lambda _name: [])
    _stub("comfy")
    _stub("comfy.model_management")
    _stub("comfy.utils")
    _stub("node_helpers")
    if "server" not in sys.modules:
        class _Routes:
            def post(self, _path):
                return lambda fn: fn

            def get(self, _path):
                return lambda fn: fn

        class _ServerInstance:
            def __init__(self):
                self.routes = _Routes()

            def __call__(self):
                return self

        class _PromptServer:
            instance = _ServerInstance()

        _stub("server", PromptServer=_PromptServer)
    try:
        import folder_paths as _fp
        _fp.get_temp_directory = lambda: _TMP
    except Exception:
        pass


def load_pack():
    """加载本包入口，拿到完整 NODE_CLASS_MAPPINGS。"""
    global _PACK
    if _PACK is None:
        _prepare_env()
        path = os.path.join(PKG, "__init__.py")
        spec = importlib.util.spec_from_file_location(
            "qg_pack_contract", path, submodule_search_locations=[PKG])
        _PACK = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _PACK
        spec.loader.exec_module(_PACK)
    return _PACK


def is_v3(cls):
    return hasattr(cls, "GET_NODE_INFO_V1") and hasattr(cls, "define_schema")


def _jsonable(value):
    """把契约里的 tuple / Enum / Path 归一成可写 JSON 的值。"""
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "value"):
        return _jsonable(value.value)
    return str(value)


def _hidden(value):
    """V3 的 OUTPUT_NODE 基类自动注入 prompt/extra_pnginfo，不属于本包声明
    的契约；归一时剔掉，与 V1 侧基准对齐（基准里只有 unique_id/cloth_name）。

    另外 V3 的 ``get_v1_info`` 把每个 hidden 值包成单元素 tuple
    （``{"unique_id": ("UNIQUE_ID",)}``），V1 侧基准是裸标记
    （``{"unique_id": "UNIQUE_ID"}``）。单元素容器展开成裸值。
    """
    out = {}
    for key, item in (value or {}).items():
        if key in ("prompt", "extra_pnginfo"):
            continue
        if isinstance(item, (tuple, list)) and len(item) == 1:
            item = item[0]
        out[key] = item
    return _jsonable(out)


def _tooltips(value):
    """V3 兼容视图对未声明 tooltip 的输出回填 None，V1 侧没有这个值；
    剔掉 None 才能让纯形态迁移的契约保持一致。"""
    return _jsonable([v for v in (value or []) if v is not None])


def _output_names(names, types):
    """空输出名统一按对应输出类型填充。

    ``QG_Watermark`` 的 V1 源码不写 ``RETURN_NAMES``（空 tuple），
    ``GET_NODE_INFO_V1`` 因此给出空列表；但真机 ``/object_info`` 与前端会用
    输出类型名回落显示。V3 侧 ``Schema.get_v1_info`` 强制回落 ``io_type``，
    **根本表达不出空输出名**，若不归一这个节点永远迁不过去。
    基准文件保持一字不改，在比对层把两侧都折成「空名 → 类型名」。
    """
    types = list(_jsonable(types) or [])
    names = list(_jsonable(names) or [])
    if not names:
        return types
    if len(names) != len(types):
        return names
    return [n if n else t for n, t in zip(names, types)]


# V3 的 GET_NODE_INFO_V1() 会在 meta 里塞 V1 没有的固有字段；
# 归一时剔掉，避免纯形态迁移被误判成契约漂移。
_V3_ONLY_META = ("multiselect",)

# V3 的 io.String.Input 即使没写 multiline，也会在视图里补 multiline:false；
# V1 基准里绝大多数 STRING 没有这个键（只有 3 个节点显式写了 False）。
# 仅 V3 侧剔除 multiline:false；V1 侧保留，避免误伤那 3 个纯 V1 节点。
_V3_STRING_ONLY_META = ("multiline",)

# 这 3 处 STRING 在 V1 源码里显式声明了 multiline:false（基准也保留了该键），
# 迁到 V3 后不能剔除，否则纯形态迁移会被误判漂移。
_KEEP_MULTILINE_FALSE = {
    ("QG_MaskByName", "name"),
    ("QG_PhotoSheet", "caption"),
    ("QG_PhotoSheetMixed", "caption"),
}


def normalize_spec(spec, is_v3=False, keep_multiline=False):
    """单条输入契约归一到 V1 形态。"""
    if not isinstance(spec, (tuple, list)) or len(spec) == 0:
        return _jsonable(spec)
    head = spec[0]
    meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if head == "COMBO":
        options = meta.get("options", [])
        rest = {k: v for k, v in meta.items()
                if k not in ("options",) + _V3_ONLY_META}
        return [_jsonable(options), _jsonable(rest)]
    rest = {k: v for k, v in meta.items() if k not in _V3_ONLY_META}
    if (is_v3 and head == "STRING" and rest.get("multiline") is False
            and not keep_multiline):
        rest = {k: v for k, v in rest.items() if k not in _V3_STRING_ONLY_META}
    return [_jsonable(head), _jsonable(rest)]


def _combo_outputs_v3(cls, info):
    """V3 的 GET_NODE_INFO_V1() 把 Combo.Output 压成字符串 'COMBO'，而
    V1 基准里 combo 输出通道写的是选项列表本身（前端靠它把输出口标成 COMBO）。
    从 schema.outputs 里把 options 补回，纯形态迁移才零漂移。"""
    values = list(info.get("output") or [])
    if "COMBO" not in values:
        return _jsonable(values)
    try:
        outs = list(cls.GET_SCHEMA().outputs or [])
    except Exception:
        return _jsonable(values)
    restored = []
    for idx, value in enumerate(values):
        if value == "COMBO" and idx < len(outs):
            opts = getattr(outs[idx], "options", None)
            if isinstance(opts, list) and opts:
                restored.append(_jsonable(opts))
                continue
        restored.append(value)
    return _jsonable(restored)


def as_v1(cls):
    """把 V1 / V3 节点类统一成同一份字典契约。"""
    if is_v3(cls):
        info = cls.GET_NODE_INFO_V1()
        groups = info.get("input") or {}
        node_id = str(info.get("name") or "")
        spec = {}
        for group in ("required", "optional"):
            for name, value in (groups.get(group) or {}).items():
                spec[name] = {
                    "group": group,
                    "spec": normalize_spec(
                        value, is_v3=True,
                        keep_multiline=(node_id, name) in _KEEP_MULTILINE_FALSE),
                }
        return {
            "schema": "v3",
            "input_order": [k for group in ("required", "optional")
                            for k in (groups.get(group) or {})],
            "spec": spec,
            "hidden": _hidden(groups.get("hidden") or {}),
            "output": _combo_outputs_v3(cls, info),
            "output_name": _output_names(info.get("output_name"),
                                         info.get("output")),
            "output_tooltips": _tooltips(info.get("output_tooltips") or []),
            "category": str(getattr(cls, "CATEGORY", "") or ""),
            "description": str(getattr(cls, "DESCRIPTION", "") or ""),
            # V1 侧基准里 display_name 恒为空（显示名走在 NODE_DISPLAY_NAME_MAPPINGS），
            # V3 的 schema.display_name 不进契约比对，避免纯形态迁移误报漂移。
            "display_name": "",
        }
    raw = cls.INPUT_TYPES() or {}
    spec = {}
    for group in ("required", "optional"):
        for name, value in (raw.get(group) or {}).items():
            spec[name] = {"group": group, "spec": normalize_spec(value)}
    return {
        "schema": "v1",
        "input_order": [k for group in ("required", "optional")
                        for k in (raw.get(group) or {})],
        "spec": spec,
        "hidden": _jsonable(raw.get("hidden") or {}),
        "output": _jsonable(getattr(cls, "RETURN_TYPES", ()) or ()),
        "output_name": _output_names(getattr(cls, "RETURN_NAMES", None),
                                     getattr(cls, "RETURN_TYPES", ())),
        "output_tooltips": _jsonable(getattr(cls, "OUTPUT_TOOLTIPS", ()) or ()),
        "category": str(getattr(cls, "CATEGORY", "") or ""),
        "description": str(getattr(cls, "DESCRIPTION", "") or ""),
        "display_name": "",
    }


def describe(cls):
    """精简视图：字段顺序、类型、默认值可比对，不掺环境噪声。"""
    full = as_v1(cls)
    return {
        "schema": full["schema"],
        "input_order": full["input_order"],
        "inputs": {k: v["spec"] for k, v in full["spec"].items()},
        "output": full["output"],
        "output_name": full["output_name"],
        "output_tooltips": full["output_tooltips"],
        "category": full["category"],
        "description": full["description"],
        "display_name": full["display_name"],
        "hidden": full["hidden"],
    }


def inputs_v1(cls):
    """返回与 V1 ``INPUT_TYPES()`` 同形的字典，COMBO 已归一成选项列表。

    V3 基类的 ``INPUT_TYPES()`` 给的是 ``("COMBO", {options: [...]})``；
    专属测试里按 ``spec["required"]["rule"][0] == 选项列表`` 读的断言会拿到
    字符串 ``"COMBO"``。这里统一折回 V1 形态。
    """
    full = as_v1(cls)
    out = {}
    for name, item in full["spec"].items():
        out.setdefault(item["group"], {})[name] = tuple(item["spec"])
    if full["hidden"]:
        out["hidden"] = full["hidden"]
    return out


def outputs_of(cls):
    """返回 ``(types, names, is_list)`` 三个 tuple，V1 / V3 通用。

    专属测试过去直接读 ``RETURN_TYPES`` / ``RETURN_NAMES`` / ``OUTPUT_IS_LIST``。
    V3 基类虽然也提供这三个 classproperty，但值是从 schema 生成的 **list**，
    与基准的 tuple 比较会假红；这里统一折成 tuple。
    """
    if is_v3(cls):
        info = cls.GET_NODE_INFO_V1()
        # combo 输出通道：'COMBO' 还原成 options 列表，与 as_v1 同口径。
        outputs = _combo_outputs_v3(cls, info)
        return (tuple(outputs),
                tuple(info.get("output_name") or ()),
                tuple(info.get("output_is_list") or ()))
    return (tuple(getattr(cls, "RETURN_TYPES", ()) or ()),
            tuple(getattr(cls, "RETURN_NAMES", ()) or ()),
            tuple(getattr(cls, "OUTPUT_IS_LIST", ()) or ()))


def fingerprint_of(cls, **kwargs):
    """调用缓存指纹：V3 用 ``fingerprint_inputs``，V1 用 ``IS_CHANGED``。

    V3 类没有 ``IS_CHANGED`` 属性（纯改名），专属测试直接调旧名会 AttributeError。
    """
    fn = (getattr(cls, "fingerprint_inputs", None) if is_v3(cls) else None)
    if fn is None:
        fn = getattr(cls, "IS_CHANGED")
    return fn(**kwargs)


def iter_nodes():
    """返回 {注册 key: 节点类}，按 key 排序保证基准可复现。"""
    pack = load_pack()
    mapping = pack.NODE_CLASS_MAPPINGS or {}
    return {key: mapping[key] for key in sorted(mapping)}


def run_node(cls, *args, **kwargs):
    """执行节点并统一折成 tuple；V3 的 NodeOutput 可解包但不是 tuple。"""
    if is_v3(cls):
        result = cls.execute(*args, **kwargs)
        return tuple() if result is None else tuple(result)
    instance = cls()
    method = getattr(instance, cls.FUNCTION)
    result = method(*args, **kwargs)
    return tuple() if result is None else tuple(result)


def snapshot():
    data = {
        "note": "迁移前黄金基准；迁移期不得手改。换机/换环境需重新生成。",
        "node_count": len(iter_nodes()),
        "nodes": {key: describe(cls) for key, cls in iter_nodes().items()},
    }
    with open(BASELINE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return data


def _changed_fields(old, new):
    """返回契约差异字段；schema 是声明形态（v1/v3），迁移期必然变化，不比。"""
    return sorted(k for k in set(old) | set(new)
                  if k != "schema" and old.get(k) != new.get(k))


def check():
    if not os.path.isfile(BASELINE):
        print("FAIL 基准不存在，请先运行 --snapshot")
        return 1
    with open(BASELINE, encoding="utf-8") as f:
        base = json.load(f)
    current = {key: describe(cls) for key, cls in iter_nodes().items()}
    before, after = base.get("nodes", {}), current
    # 基准是按旧口径录的（空 RETURN_NAMES → 空列表），同样过一遍 _output_names，
    # 否则归一后的「空名→类型名」会和基准里的空列表对不上。
    before = {k: dict(v) for k, v in before.items()}
    for node in before.values():
        node["output_name"] = _output_names(node.get("output_name"),
                                            node.get("output"))
    bad = 0
    for key in sorted(set(before) | set(after)):
        if key not in before:
            print("FAIL 新增节点", key)
            bad += 1
        elif key not in after:
            print("FAIL 丢失节点", key)
            bad += 1
        elif _changed_fields(before[key], after[key]):
            changed = _changed_fields(before[key], after[key])
            print("FAIL 契约变化", key, changed)
            bad += 1
    if base.get("node_count") != len(after):
        print("FAIL 节点数", base.get("node_count"), "→", len(after))
        bad += 1
    if bad:
        print("契约比对失败：%d 项" % bad)
        return 1
    print("契约比对通过：%d 个节点，差异 0" % len(after))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        data = snapshot()
        print("基准已写入 %s：%d 个节点" % (BASELINE, data["node_count"]))
        return 0
    if args.check:
        return check()
    if args.list:
        for key, cls in iter_nodes().items():
            d = describe(cls)
            print("%-28s %s 输入 %d 输出 %s" % (
                key, d["schema"], len(d["input_order"]), d["output"]))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
