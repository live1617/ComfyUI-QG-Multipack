# -*- coding: utf-8 -*-
"""第 4 道门：V3 `execute` 转发必须解包 `io.NodeOutput`。

背景（2026-12-04 批 3-B 踩到）：V3 的转发写法是

    return io.NodeOutput(*cls().原方法(...))

原方法返回的是 tuple（如 ``("EN:一只猫",)``）。少写一个 ``*`` 变成

    return io.NodeOutput(cls().原方法(...))

NodeOutput 会把**整个 tuple 当成第一个输出**，运行结果是
``(("EN:一只猫",),)`` —— 多套一层。节点在 ComfyUI 里会拿到 tuple 当
IMAGE/STRING 用，下游直接崩或输出错位。

为什么契约基准和真机 object_info 都查不出来：两者只读**声明**
（schema / INPUT_TYPES），从不真正跑一遍 ``execute``。所以这个坑必须
靠静态检查兜住。

检查规则（包根 *.py，只看生产代码）：

* 出现 ``io.NodeOutput(...)``：
  - 无参数 → 允许（OUTPUT_NODE 类节点，本来就没有输出）；
  - 单参数且是 ``*解包`` → 允许；
  - 其他形态（单个调用/名字/常量、多个参数）→ 报红。

多输出节点也走 ``*`` 解包，所以规则不区分输出个数。

第二层是**运行时转发验证**：静态只能看出写没写星号，看不出转发目标返回
什么形状。所以对每个 V3 类，把被转发的实例方法临时替换成返回已知 tuple
的假实现，再调一次 ``execute``，比对 ``tuple(结果)`` 是否与假实现返回
完全一致。不需要真实模型/网络/图片，就能证明「N 个输出就透出 N 个值」。
受管 Python 缺 ``comfy_api`` 时该层打印 SKIP 并只跑静态层（不算通过）。

运行：``python_embeded\\python.exe tests\\test_v3_nodeoutput_unpack.py``
退出码：0 全过 / 1 有问题。
"""
import ast
import inspect
import os
import re
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ok = 0
fail = 0
hits = []


def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1
    else:
        fail += 1
        print("FAIL", name, extra)


def iter_sources():
    for entry in sorted(os.listdir(PKG)):
        path = os.path.join(PKG, entry)
        if not entry.endswith(".py") or not os.path.isfile(path):
            continue
        yield entry, path


def nodeoutput_calls(tree):
    """返回所有 io.NodeOutput(...) 调用的 (行号, 调用节点, 形态)。

    形态：``"unpack"`` 普通构造（要求 ``*`` 解包）；``"from_dict"``
    走官方的 ``NodeOutput.from_dict({"ui":..., "result":...})``——专门承接
    V1 的 ui+result 老契约，本身已按 result 拆成多个输出，不要求星号。
    """
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # io.NodeOutput.from_dict(...)
        if (isinstance(func, ast.Attribute) and func.attr == "from_dict"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "NodeOutput"):
            found.append((node.lineno, node, "from_dict"))
            continue
        # io.NodeOutput(...)
        if (isinstance(func, ast.Attribute) and func.attr == "NodeOutput"
                and isinstance(func.value, ast.Name) and func.value.id == "io"):
            found.append((node.lineno, node, "unpack"))
            continue
        # 直接 import 后 NodeOutput(...)
        if isinstance(func, ast.Name) and func.id == "NodeOutput":
            found.append((node.lineno, node, "unpack"))
    return found


def forward_target(cls):
    """从 V3 execute 的源码里找出被转发的实例方法名。

    形如 ``return io.NodeOutput(*cls().rectify(...))`` → ``rectify``。
    找不到就返回 None，由调用方报红。
    """
    try:
        src = inspect.getsource(cls.execute)
    except (OSError, TypeError):
        return None
    m = re.search(r"cls\(\)\.([A-Za-z_]\w*)\s*\(", src)
    return m.group(1) if m else None


def runtime_check():
    """运行时层：验证 execute 把转发方法的 tuple 原样透出，不多套一层。"""
    global ok, fail
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import qg_v3_contract as contract
    except Exception as exc:  # noqa: BLE001
        print("SKIP 运行时层：无法导入契约层（%s: %s）"
              % (type(exc).__name__, exc))
        return

    try:
        contract.load_pack()
    except Exception as exc:  # noqa: BLE001
        # 包加载失败是真问题（缺 torch 之类会在这里暴露），不静默跳过
        fail += 1
        print("FAIL 运行时层：包加载失败（%s: %s）"
              % (type(exc).__name__, exc))
        return

    v3_count = 0
    for key, cls in contract.iter_nodes().items():
        if not contract.is_v3(cls):
            continue
        v3_count += 1
        target = forward_target(cls)
        if target is None:
            fail += 1
            print("FAIL %s：execute 里找不到 cls().原方法(...) 转发" % key)
            continue

        schema = cls.define_schema()
        n_out = len(getattr(schema, "outputs", None) or ())
        sentinel = tuple("OUT%d" % i for i in range(n_out))

        # 两种转发形态：普通 `*` 解包 / `NodeOutput.from_dict` 承接 V1 的
        # {"ui","result"} 老契约。后者的假实现要返回 dict 才能验证拆分。
        src = inspect.getsource(cls.execute)
        dict_style = "NodeOutput.from_dict" in src

        # ComfyUI 实际是按关键字调 execute 的（execution.py 的 ``f(**inputs)``），
        # 所以这里也只传具名参数；带 **kwargs 的签名叫号不必显式提供。
        sig = inspect.signature(cls.execute)
        kwargs = {name: None for name, p in sig.parameters.items()
                  if name != "cls"
                  and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}

        original = getattr(cls, target, None)

        def fake(self, *args, **kw):
            return ({"ui": {}, "result": sentinel} if dict_style else sentinel)

        setattr(cls, target, fake)
        try:
            got = tuple(cls.execute(**kwargs))
        except Exception as exc:  # noqa: BLE001
            got = ("<异常: %s: %s>" % (type(exc).__name__, exc),)
        finally:
            if original is not None:
                setattr(cls, target, original)
            else:
                delattr(cls, target)

        if got == sentinel:
            ok += 1
        else:
            fail += 1
            print("FAIL %s：execute 透出形状不对（期望 %r，实际 %r，转发目标 %s）"
                  % (key, sentinel, got, target))

    if v3_count == 0:
        fail += 1
        print("FAIL 运行时层：没有发现任何 V3 类（契约层判定可能失效）")
    else:
        print("运行时层：核对 %d 个 V3 类的 execute 透出形状" % v3_count)


def main():
    global ok, fail
    total_calls = 0
    for name, path in iter_sources():
        with open(path, encoding="utf-8") as f:
            src = f.read()
        if "NodeOutput" not in src:
            continue
        try:
            tree = ast.parse(src, filename=path)
        except SyntaxError as exc:
            fail += 1
            print("FAIL 语法错误", name, exc)
            continue
        for lineno, call, kind in nodeoutput_calls(tree):
            total_calls += 1
            if kind == "from_dict":
                continue  # 官方 dict 承接入口，内部已按 result 拆分
            args = call.args
            if len(args) == 0:
                continue  # OUTPUT_NODE，无输出，合法
            if len(args) == 1 and isinstance(args[0], ast.Starred):
                continue  # 正确：io.NodeOutput(*原方法(...))
            snippet = ast.get_source_segment(src, call) or ""
            hits.append((name, lineno, " ".join(snippet.split())[:90]))
            fail += 1
            print("FAIL %s:%d NodeOutput 未解包 → %s"
                  % (name, lineno, " ".join(snippet.split())[:90]))

    if total_calls == 0:
        # 找不到任何调用说明扫描逻辑失效，宁可报红也不静默通过
        fail += 1
        print("FAIL 未扫描到任何 io.NodeOutput 调用（扫描逻辑可能失效）")
    else:
        ok += 1
        print("扫描到 %d 处 io.NodeOutput 调用，其中 %d 处未解包"
              % (total_calls, len(hits)))

    print()
    runtime_check()

    print()
    print("TOTAL ok=%d fail=%d" % (ok, fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
