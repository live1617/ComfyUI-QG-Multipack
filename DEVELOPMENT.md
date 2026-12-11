# 开发相关说明

> 本文档从 README 抽出独立维护（2026-11-25 起，开发向内容不再写进 README，
> README 只留入口引用）。另有本机开发纪律文档 `开发规范.md`（不进 git，
> 仅本地）。

## 目录结构

```
ComfyUI-QG-Multipack/
├── __init__.py                 节点注册、翻译服务商接口（/qg_translate/*）
├── birefnet_node.py            QG_BiRefNet
├── mask_by_name_node.py        QG_MaskByName（+ mask_by_name_helpers.py）
├── translate_core.py           翻译核心：服务商预设与多模型、config.json、HTTP、缓存
├── translate_node.py           QG_Translate（外壳，可单独删除）
├── prompt_translate_node.py    QG_PromptTranslate（+ 百度翻译通道）
├── image_to_prompt_node.py     QG_ImageToPrompt（图像反推，复用服务商配置）
├── prompt_optimize_node.py     QG_PromptOptimize（提示词优化，复用上面那套 HTTP/流式层）
├── prompt_rules.py             规则库：四组规则的内置默认 + rules.json 读写
├── qwen_text_encode_node.py    QG_QwenTextEncode + QG_QwenRestore（GPL 移植）
├── qwen_prompt_optimizer_node.py     QG_QwenPromptOptimizer（GPL 移植，llama-cpp 提示词优化）
├── qwen_prompt_optimizer_runtime.py  上面的运行时：模型加载/卸载 + 提示词组装（GPL 移植）
├── qwen_image_system_prompt_t2i.py / _i2i.py / _reverse.py  提示词优化的 system prompt 资产（GPL，原样复制）
├── face_rectify_node.py        QG_FaceRectify
├── qg_id_photo_prompt.py       QG_IDPhotoPrompt（13 维提示词，选项表是 JS/词表单一真源）
├── photo_sheet_mixed_node.py   QG_PhotoSheetMixed（13 版式数据表 + 统一排版引擎）
├── qg_id_photo_size_picker.py  QG_IDPhotoSizePicker（尺寸选择，preset 可连裁剪/参数节点的下拉）
├── qg_multi_photo_sheet.py     QG_MultiPhotoSheet（多人各占一格拼到同一张纸，统一格居中裁切）
├── qg_remove_background_v2.py  QG_RemoveBackgroundV2（BiRefNet 粗分割 + ViTMatte/PyMatting/GuidedFilter 细节精修）
├── qg_ben3_node.py             QG_BEN3RemoveBackground（V3；独立释放节点已移除，用主节点 keep_model_loaded 开关）
├── ben3_runtime.py             BEN3 推理运行时（用户自有插件，MIT；含 NaN/空批次防护）
├── LICENSE-BEN3-MIT.txt / DINOV3-LICENSE.md  上者的 MIT 与 DINOv3 权重许可全文
├── web/                        前端脚本（逐个说明见 README「前端增强」一章）
├── workflows/                  两份可直接加载的证件照示例工作流 json
├── models/id_photo/            内置证件照服装/发型素材（7 分类 200 张 + 提示词 JSON）
├── models/marriage_cloth/      内置结婚登记照服装素材（81 张）
├── assets/fonts/               随包开放许可字体：Noto Sans SC (OFL 1.1) + OFL.txt
├── locales/zh/nodeDefs.json    中文界面文案与 tooltip（ComfyUI 官方前端 i18n 标准）
├── translations/zh-CN/         交给汉化插件的词表（Nodes/Menus，见下方「汉化词表」）
├── tests/                      纯函数单测（python -m pytest tests）
├── shape_predictor_5_face_landmarks.dat  人脸 5 点模型
├── config.example.json         config.json（在 ComfyUI/user/ComfyUI-QG-Multipack/）的空字段模板
├── .gitignore                  排除 config.json / rules.json / 运行产物 / 商业字体 fonts/
├── rules.json                  规则库（运行时生成于 user 目录；插件目录可能残留旧副本）
├── SOURCE-NOTES.md             来源与搬运说明（哪些是原创、哪些是搬运）
└── THIRD-PARTY-NOTICES.md      第三方代码与模型许可
```

## 汉化词表（两套标准，各自独立）

本包的中文文案有两套词表，对应两个不同生态，**不要合并、也不要互相套用字段**：

| 文件 | 标准 | 谁在读 | 字段口径 |
|---|---|---|---|
| `locales/zh/nodeDefs.json` | ComfyUI 官方前端 i18n | ComfyUI 前端自动加载 | 节点 key → `display_name` / `description` / `inputs`({name,tooltip}) / `outputs`（**输出索引字符串** "0"/"1"…） |
| `translations/zh-CN/Nodes/`、`Menus/ComfyUI-QG-Multipack.json` | ComfyUI-Global-Translation（原 AIGODLIKE 系） | 汉化插件按需加载 | 节点 key → `title` / `description` / `inputs` / `widgets` / `outputs`（**槽名/控件参数名**）；Menus 是全局下拉值映射 |

- **交付方式**：把 `translations/zh-CN/Nodes/` 与 `Menus/` 下这两个 JSON 拷进汉化插件的 `zh-CN/Nodes`、`zh-CN/Menus` 即可，插件会自动识别。本包有 34 个节点、Menus 288 条（证件照 13 维下拉的英文编号值→中文显示映射都在里面）。
- **规范约定**：`widgets` 键用源码里的真实参数名，不用界面显示名；**不写恒等翻译**（键==值的条目无意义，还会污染插件的「已翻译文本」判定）；`ui` 字段用于翻译节点内嵌 DOM 面板的英文原文——本包面板文案本身就是中文，暂不需要 `ui` 词条。分类也不用 `Categories` 词表（本包 category 已是「QG 工具」）。
- 新增/改名节点、增删控件或输出槽时，两套词表都要同步；`tests/test_i18n_standard.py` 会校验节点数、需汉化项覆盖、无恒等翻译、description 齐全。

## V1 → V3 迁移工具链（2026-12-04 起，冻结发版期间）

本包按「混合过渡」推进：V3 类（`io.ComfyNode`）直接注册进 V1 的
`NODE_CLASS_MAPPINGS`，ComfyUI 对同一插件目录优先读 V1 入口，不做整包切换。
迁移期不 push / 不 tag / 不发版，全部迁完再随某版本一起发。

四道门禁（每批都要过）：

1. **契约零漂移**：`python tests/qg_v3_contract.py --check`。基准 `tests/v3_baseline.json`
   是迁移前快照，迁移期不得手改。契约层把 V1/V3 归一到同一形态，比对输入顺序、
   默认值、tooltip、输出名/数量、分类、描述、节点增删；`schema` 字段（v1/v3 形态）
   不参与比对。归一细则见 `tests/qg_v3_contract.py` 顶部注释。
2. **AST 覆盖哨兵**：`python tests/test_v3_ast_sentinel.py`。台账登记所有 AST 扫描型
   检查工具，分两层：扫本包 V1 声明的（`declaration`）必须切到统一契约层，扫上游
   参考源码/违禁调用的（`context`）必须留「V3 无感」评估标记。防止节点改 V3 后
   检查脚本静默跳过整组却全绿。`--selftest` 是负例自检。
3. **全量回归 + 真机**：`tests/test_*.py` 全跑（4 个缺 GPL 参考的 exit=2 是既有环境项），
   再用 8177 的 `/object_info` 核对节点槽位与契约一致。
4. **NodeOutput 解包**：`python tests/test_v3_nodeoutput_unpack.py`。静态检查每处
   `io.NodeOutput(...)` 是否带 `*` 解包，运行时再把被转发的实例方法换成假实现，
   核对 `execute` 透出的值个数与 `define_schema().outputs` 一致。

第 4 道门的由来（2026-12-04 批 3-B 真实事故）：`io.NodeOutput(cls().原方法(...))`
漏写 `*` 时，原方法返回的 tuple 会被当成**第一个输出**，实际跑出来是
`(("EN:一只猫",),)` 多套一层。前 1~3 道门都只读**声明**（schema /
`GET_NODE_INFO_V1` / `object_info`），从不执行 `execute`，所以连续两批
（3-A 两个 loader、3-B 两个翻译节点）都漏掉了它，直到回归测试直接调
`node.execute(...)` 才暴露。结论：**声明层全绿 ≠ 运行正确**，转发层必须有
一道独立门禁，且它必须真的调一次 `execute`。

改写口径（批 1 试点）：保留原实例方法体逐字不动，新增 `define_schema` 提供
V3 schema，新增 `execute` classmethod 用 `io.NodeOutput(*cls().原方法(...))` 转发。
星号不能省（见第 4 道门）。输出必须显式写 `id`（否则存档键回落成类型名，
老工作流断连）。每批改动前精确备份到 `backup/v3-migration-batchN/`，
禁止整体 `git checkout` 回滚。

批 2 补充（单 COMBO 节点）：
- V3 的 `io.Combo.Input` 在 `GET_NODE_INFO_V1()` 的 meta 里多一个 `multiselect`
  字段，契约层已归一剔除；COMBO 的 `options` 顺序、`default`、中文 tooltip
  与 V1 逐字段一致。
- 自定义输出类型用 `io.Custom(TYPE).Output("name", tooltip=...)`；V3 无法表达
  空 `output_name`（`Schema.get_v1_info` 会回落到 io_type）。因此 `QG_Watermark`
  这个 V1 空 RETURN_NAMES 的历史遗留节点暂不迁，留到收尾阶段与基准口径一起处理。
- 改实例方法名（如 `execute` → `_execute_impl`，避免与 V3 基类 classmethod 冲突）
  后必须 grep 全部调用方；专属测试若直接读 `RETURN_TYPES` / `INPUT_TYPES()` 的
  V1 形态，改用 `qg_v3_contract.as_v1(cls)` 归一后断言，并登记进 AST 哨兵台账
  （本批新增 `test_mask_top_expand.py` / `test_qg_mask_to_seg.py` 两条 declaration）。

批 3-A 补充（动态下拉 + 缓存指纹）：
- `IS_CHANGED` → `fingerprint_inputs`、`VALIDATE_INPUTS` → `validate_inputs` 是
  V1→V3 纯改名，签名（具名参数）与逻辑逐字保留；V3 类不再有 `IS_CHANGED` /
  `VALIDATE_INPUTS` 属性，任何直接调这两个旧名的专属测试都要改走新名。
- 动态下拉在 `define_schema()` 里现算 `options`（`io.Combo.Input(options=...)`），
  不能复用 V1 的 `INPUT_TYPES()` 缓存；契约层的 `describe()` 每批重算 schema，
  基准在同一环境生成，options 内容可比。真机 `object_info` 里 COMBO 是
  `["COMBO", {options, tooltip, default, multiselect}]`，与 V1 的 `[[选项], meta]`
  形态不同，靠契约层归一。
- `forceInput`：WidgetInput 子类（String/Int/Float）用 `force_input=True`，
  AnyType/MultiType 用 `extra_dict={"forceInput": True}`；两者在 V1 兼容视图里
  都归一成 `forceInput: true`，与 V1 基准一致，契约层无需额外处理。
- 本批两个 loader（`QG_SamModelLoader` / `QG_YoloDetectorLoader`）无专属测试
  依赖特殊方法，p2 覆盖工具的 V3 静态分支确认在查 `define_schema` / `execute` /
  输出 id，未静默跳过。

批 3-B 补充（服务层节点 + 静态默认值坑）：
- V3 的 `io.String.Input` 在 V1 兼容视图里会自动塞 `multiline: False`，而 V1 基准
  里只有 3 个节点显式声明了该键（`QG_MaskByName.name`、`QG_PhotoSheet(含 Mixed)
  .caption`）。契约层只在 **V3 侧**剔除值为 `False` 的 `multiline`（`True` 保留，
  它是有意义的），V1 侧原样读取 —— 这样未迁移节点不受影响。将来迁这 3 个节点时
  要改用白名单保留，否则它们会漂移。
- `VALIDATE_INPUTS` → `validate_inputs`、`IS_CHANGED` → `fingerprint_inputs` 是纯
  改名；但 p2 覆盖工具里对它们的断言写死了旧名，必须同步改成 `新名 or 旧名`
  的短路写法（`getattr(cls, "validate_inputs", None) or getattr(cls, "VALIDATE_INPUTS")`），
  这样已迁移的走新名、未迁移的仍走旧名，不用一刀切。
- 服务层节点的 `execute` 最容易被测试直接调用（`node.execute(a, b, c)`）。
  V3 化后它变成 classmethod 且返回 `io.NodeOutput`，测试要改走
  `qg_v3_contract.run_node(cls, *args)` 统一折成 tuple，否则断言会拿到
  NodeOutput 对象或嵌套 tuple。

批 3-C 补充（多输出 / ui+result / hidden / 中文参数名）：

- **Schema 没有 `optional` 参数**。V1 的 `required` / `optional` 两组在 V3 里
  合成一个 `inputs=[...]` 列表，可选性写在 `Input(..., optional=True)` 上。
  列表顺序就是 V1 的两组顺序：`required` 项在前、`optional` 项按原顺序在后，
  排错会让 `input_order` 漂移（契约门会报）。`is_output_list=True` 写在
  `Output` 上，correspond 到 V1 的 `OUTPUT_IS_LIST`。
- **V3 基类自带 `RETURN_TYPES` / `RETURN_NAMES` / `OUTPUT_IS_LIST` /
  `OUTPUT_TOOLTIPS` classproperty**，值由 schema 现算，但类型是 **list**。
  专属测试里 `node.RETURN_TYPES == ("STRING",)` 会假红。契约层新增
  `outputs_of(cls)` 统一折成 `(types, names, is_list)` 三个 tuple。
- **V3 基类的 `INPUT_TYPES()` 是 COMBO 形态**：`("COMBO", {options: [...]})`，
  不是 V1 的 `([选项], meta)`。专属测试按 `spec["required"]["rule"][0]` 取选项
  列表时会拿到字符串 `"COMBO"`。契约层新增 `inputs_v1(cls)` 折回 V1 形态。
- **hidden 归一**：`Schema.get_v1_info` 把每个 hidden 值包成单元素 tuple
  （`{"unique_id": ("UNIQUE_ID",)}`），V1 基准是裸标记。契约层 `_hidden`
  已把单元素容器展开；`prompt/extra_pnginfo` 仍照旧剔除（OUTPUT_NODE 自动注入）。
  注意专属测试里 `cls.IS_CHANGED` 要改成 `qg_v3_contract.fingerprint_of(cls, **kw)`。
- **V1 的 `{"ui": {...}, "result": (...)}` 返回形态**用官方
  `io.NodeOutput.from_dict(...)` 承接，不要 `io.NodeOutput(*dict)`——后者会把
  字典的 key 当输出值展开。`QG_QwenPromptOptimizer.optimize` 就是这种形态。
  第 4 道门已支持该写法：静态层放行 `NodeOutput.from_dict`，运行时层把假实现
  换成返回 dict，核对拆分后的个数与 `define_schema().outputs` 一致。
- **第 4 道门的调用方式改成按关键字**（`cls.execute(**{...})`）。ComfyUI 实际
  执行就是 `f(**inputs)`（`execution.py` 的 `_async_map_node_over_list`），用
  位置参数调 `execute(cls, **kwargs)` 这类签名会假红。
- **中文参数名可直接做 V3 input id**（`io.String.Input("用户提示词", ...)`），
  `GET_NODE_INFO_V1` 原样保留，契约与本包 V1 基准一致。
- **标准库 `io` 与 V3 `io` 撞名**时，把标准库改名（`import io as _pyio`），
  V3 保持 `from comfy_api.latest import io`，别反过来——全包统一用 `io` 表示 V3。
- 本批三个节点（`QG_PromptOptimize` / `QG_ImageToPrompt` /
  `QG_QwenPromptOptimizer`）覆盖了多输出（含 BOOLEAN 第三位）、输出列表通道、
  hidden.unique_id、dict 返回形态与中文 id。真机三条链都执行到了节点自身的
  业务报错（空输入 / 未配置服务商 / 缺 llama_cpp），证明转发层与参数传递正确。
- **交接班提醒**：本批两个翻译节点（`QG_Translate` / `QG_PromptTranslate`）曾
  漏写 NodeOutput 的 `*`，靠 `test_p2_live_paths.py` 真实执行才暴露，因此新增
  第 4 道门。以后每批先跑第 4 道门再谈真机。

批 3-D 补充（自定义类型输入 / 英文输出名 / 无默认值下拉）：

- 🔴 **类必须继承 `io.ComfyNode`**。契约层 `as_v1()` 靠「是不是 V3 类」分流；
  漏写基类时它会走 V1 分支去调 `cls.INPUT_TYPES()`，报
  `AttributeError: type object 'X' has no attribute 'INPUT_TYPES'`。
- 🔴 **`import io` 拿到的是标准库 `io`，不是 V3 的 io**。V3 必须写
  `from comfy_api.latest import io`；写错时类定义处直接
  `AttributeError: module 'io' has no attribute 'ComfyNode'`，节点导入失败、
  总数从 32 掉到 31（契约门「丢失节点」会拦）。
- **自定义类型既能做输出也能做输入**：`io.Custom("QG_YOLO_DETECTOR").Input(
  "detector", tooltip=...)`、`io.Custom("QG_SAM_MODEL").Input(..., optional=True)`，
  `GET_NODE_INFO_V1` 的 type 原样保留为字符串；`io.Custom(SEGS_TYPE).Output("segs")`
  同理。这类端口在前端就是普通插槽，不需要额外注册。
- **COMBO 不写 `default` 时 V3 不会替你补**。`io.Combo.Input("detail_method",
  options=...)` 生成的 meta 里没有 `default` 键，与 V1 基准一致；若 V3 侧补了
  默认值反而会让契约门报漂移。需要默认值时显式写 `default=`。
- **输出名要显式给**：`Output.__init__` 里 `display_name = display_name or id`，
  所以 `io.Image.Output("IMAGE")` → `output_name == "IMAGE"`，
  `io.Image.Output("image")` → `"image"`。本包这三个节点输出名是英文
  （`image` / `IMAGE` / `MASK` / `segs`），照抄原值即可；**只有「空输出名」是
  V3 表达不出来的**（回落 `io_type`），仍留给 `QG_Watermark` 收尾处理。
- **没有 `OUTPUT_TOOLTIPS` 的节点**在 V3 侧会给 `[None]`，V1 基准是空 tuple。
  契约层 `_tooltips` 已过滤 `None`；真机 `/object_info` 是 `[None]`，前端不显示
  提示，行为与 V1 一致。
- 本批三个节点（`QG_FaceAlign` / `QG_RemoveBackgroundV2` /
  `QG_SimpleSegDetector`）还覆盖了「英文输出名」「18 项动态模型下拉」
  「自造类型进出自如」。真机结论：`QG_FaceAlign` 整链 `status=success` 出图；
  `QG_RemoveBackgroundV2` 进入 BiRefNet 推理阶段持续 60s 无 TypeError（参数传递
  正确，仅权重加载慢，已手动中断）；`QG_SimpleSegDetector` 的 detector 自定义
  类型被下游正确接受，并命中节点自身的「批次必须为 1」业务校验。
- **三个专属测试改走契约层**：`test_face_align` / `test_remove_background_v2` /
  `test_qg_simple_seg_detector` 原来的 `cls.INPUT_TYPES()`、`cls.RETURN_TYPES`、
  `cls.RETURN_NAMES`、`cls.OUTPUT_TOOLTIPS` 分别换成 `inputs_v1(cls)`、
  `outputs_of(cls)[0..1]`、`as_v1(cls)["output_tooltips"]`，并已登记进哨兵
  declaration 台账（现 9 项工具）。

批 3-E 补充（空输出名口径 / 实例不可变 / 无效的 RETURN_TOOLTIPS）：

- 🔴 **V3 节点实例在执行时被 `lock_class` 锁住，`__init__` 里不能写
  `self.xxx`**。ComfyUI 执行前会 `PREPARE_CLASS_CLONE` 克隆节点类，再用
  `comfy_api.internal.lock_class` 把实例的 `__setattr__` 换成抛异常版本，
  然后才 `cls()`。于是 `def __init__(self): self._prefix = ...` 会在真机报
  `AttributeError: Cannot set attribute '_prefix' on immutable instance of
  QGMaskByNameClone`（契约门、哨兵、p2 都查不出，只有真机 `/prompt` 才暴露）。
  口径：V3 节点不要有实例状态；确需「每实例」的东西改用模块级常量或函数内
  局部值。`QG_MaskByName` 的预览前缀已改为模块常量 `_PREVIEW_PREFIX`（文件名
  本身带时间戳 + 随机串，固定前缀不会互相覆盖）。全包已复查：其余 `self.x =`
  都在 `QGSeg` / `QGSamModel` / `QGYoloDetector` 这类纯数据辅助类里，不受影响。
- **空输出名终于有口径了**：`QG_Watermark` 的 V1 源码不写 `RETURN_NAMES`，
  基准里 `output_name` 是 `[]`，而 V3 的 `Schema.get_v1_info` 强制回落
  `io_type`，**表达不出空名**。契约层新增 `_output_names(names, types)`：
  两侧统一折成「空名 → 用对应输出类型名」，基准文件一字未改，`--check` 里
  基准值也过同一函数。真机 `/object_info` 本来就是 `['IMAGE']`，所以这个归一
  是把契约对齐到真机行为，不是迁就 V3。`QG_IDCardSheet` 同样是空名，一并受益。
- **`_KEEP_MULTILINE_FALSE` 白名单**：`QG_MaskByName.name`、`QG_PhotoSheet.caption`、
  `QG_PhotoSheetMixed.caption` 这三处 V1 源码显式写了 `multiline: false`，
  基准里保留该键；而 V3 默认剔除 `multiline:false`。迁到 V3 的节点要按
  `(node_id, input_id)` 白名单保留，否则纯形态迁移被判漂移。`normalize_spec`
  新增 `keep_multiline` 参数，`as_v1` 用 `GET_NODE_INFO_V1()["name"]` 拼 key。
- **`RETURN_TOOLTIPS` 是无效写法**：ComfyUI 的 `server.py` 只读
  `OUTPUT_TOOLTIPS`（`node_typing.py` 也只声明这个）。本包有 3 个节点写错
  （`id_photo_params_node.py` / `portrait_matte_node.py` /
  `qg_id_photo_size_picker.py`），真机一直没有输出提示。迁移期保持既有行为
  （V3 侧不写 tooltip），拼写问题留统一修正（ISSUES #226）。
  → **已在批 3-L 收尾**：V3 里不需要还原 `OUTPUT_TOOLTIPS` 属性，直接给各输出的
  `Output(tooltip=)` 即可（`Custom/Int/String/Combo/Image/Mask` 六种类型都支持），
  详见本节末尾「批 3-L」。
- **`OUTPUT_NODE = True` 换成 `Schema(is_output_node=True)`**，
  `GET_NODE_INFO_V1` 与真机 `/object_info` 的 `output_node` 都是 `True`。
- 本批三个节点（`QG_Watermark` / `QG_MaskByName` / `QG_PortraitMatte`）真机结论：
  水印与「人像抠图（crop_only）」两条链 `status=success` 真实出图；
  `QG_MaskByName` 在 `name` 留空时稳定命中自身的 `NO_NAME` 校验（说明实例化、
  参数传递、`from_dict` 拆分全部正常；改前是 immutable 崩溃）。
- 通用测试 `test_edge_cases.py` 里的 `wm.QGWatermark().execute(...)` /
  `pm.QGPortraitMatte().execute(...)` **无需改**：V3 的 `execute` 是
  classmethod，经实例访问时 `cls` 自动绑定，剩下的位置参数正好对齐原签名。

### 批 3-F（2026-12-04）：两个排版节点 + 声明敏感测试升层

迁移 `QG_PhotoSheet`（14 控件、3 个带 `label_on/off` 的 BOOLEAN、421 项动态字体下拉、4 输出）与 `QG_PhotoSheetMixed`（9 控件、13 版式下拉、3 输出）。两个新口径：

- **`io.Boolean.Input(..., label_on=..., label_off=...)` 原样透传**，契约层无需归一；真机 `/object_info` 的 `label_on/label_off` 与 V1 基准一致。
- **批 3-E 预留的 `_KEEP_MULTILINE_FALSE` 白名单此时生效**：两节点的 `caption` 都是 V1 显式 `multiline:false`，V3 默认剔除该键；靠 `("QG_PhotoSheet","caption")` / `("QG_PhotoSheetMixed","caption")` 两条保留，契约零漂移。迁移其它节点时若基准里也显式写了 `multiline:false`，先查这个白名单。

**哨兵台账层级修正**：`test_photo_sheet_mixed.py` 批 1 登记为 `context`（理由是「AST 只解析上游 GPL 参考源码」），但第 5 节其实还直接读本包 `INPUT_TYPES()/RETURN_TYPES/FUNCTION`——是声明敏感型。V3 化后这些会静默取到 V3 基类形态导致假红。已切到 `inputs_v1/outputs_of/as_v1`，台账升为 `declaration`。**教训：登记台账时按「测试里是否读本包节点声明」判定，不能只看文件主体在做什么。**

四道门全绿，真机两条链 `status=success` 出图。通用测试 `test_edge_cases.py` 的 `pmx.QGPhotoSheetMixed().execute(...)` 无需改（classmethod 经实例访问自动绑定 `cls`）。备份 `backup/v3-migration-batch3f/`。

### 批 3-G（2026-12-04）：combo 输出通道 + 自定义类型输出 + 无效 tooltip 冻结

迁移 `QG_IDPhotoSizePicker`（第 1 槽 combo 输出）与 `QG_IDPhotoParams`（第 1 槽 `QG_IDPHOTO_PARAMS` 自定义类型、5 输出）。

🔴 **combo 输出通道的 V3 表达**：`io.Combo.Output(id, options=...)` 在 `GET_NODE_INFO_V1()` 里被压成字符串 `'COMBO'`，丢掉 V1 基准中「选项列表本身作输出类型」的形态。契约层新增 `_combo_outputs_v3()`，从 `cls.GET_SCHEMA().outputs` 里按索引取 `Combo.Output.options` 补回。**必须 `as_v1` 和 `outputs_of` 两处都调用**——只补 `as_v1` 会让契约门绿、但专属测试走 `outputs_of` 假红（本批踩过）。真机 `/object_info` 对 V3 节点确实显示 `'COMBO'`，但 `/prompt` 提交 `SizePicker.preset -> Params.preset` 后端照样放行，`validate_node_input` 实测通过。

**`RETURN_TOOLTIPS` 冻结**：两节点原 V1 写的都是 ComfyUI 不认的 `RETURN_TOOLTIPS`，迁移期不写 tooltip（保持真机无提示）；专属测试相应改为断言 `as_v1(cls)["output_tooltips"] == []`，ISSUES #226 留统一收尾。（→ 批 3-L 已收尾：改用 `Output(tooltip=)` 并重录基准，两个测试的该断言同步改为「条数 + 非空中文 + 关键词」。）

两个专属测试（`test_id_photo_params_color` / `test_id_photo_size_picker`）原本直接读 `RETURN_TYPES/NAMES/TOOLTIPS/FUNCTION` 和 `INPUT_TYPES()`，已切 `inputs_v1/outputs_of/as_v1`，并登记进哨兵台账 declaration 层（现 11 项）。备份 `backup/v3-migration-batch3g/`。

### 批 3-H（2026-12-04）：空输出名 + 中文输出名 + hidden + 动态下拉

迁移 `QG_IDCardSheet`（19 控件、空 `RETURN_NAMES`、2 个 optional）、`QG_IDPhotoPrompt`（13 维 + seed 共 14 控件，循环生成 combo）、`QG_IDPhotoOutfit`（hidden `unique_id`、中文输出名）。三个形态确认：

- **空输出名**：`io.Image.Output()`（不写 id）配契约层 `_output_names` 归一，V1 视图回落成类型名 `IMAGE`，与真机 `/object_info` 一致。继批 3-E `QG_Watermark` 之后第二个验证点。
- **中文输出名**：`io.String.Output("提示词")` 的中文 id 在 `GET_NODE_INFO_V1()` 里原样保留为 `output_name`，无需额外 display_name。
- **hidden**：`hidden=[io.Hidden.unique_id]` 配契约层 `_hidden()` 拆单元素 tuple；真机 `/object_info` 里 hidden 显示 None（V3 基类注入的 hidden 不在 object_info 暴露），但 `/prompt` 执行时 `cls.hidden.unique_id` 正常注入，契约门按归一后的裸 `UNIQUE_ID` 比对。

**动态下拉**：`QG_IDPhotoPrompt` 的 14 个 combo 在 `define_schema` 里循环 `DIMENSIONS` 构造 `io.Combo.Input(...)`，原 `INPUT_TYPES()` 的 `default_value` 计算逻辑逐字保留。

**台账修正**：`test_id_photo_prompt.py` 批 1 登记 context（只看主体解析上游参考），但第 1/5 节也读本包 `INPUT_TYPES()/RETURN_TYPES/FUNCTION`，升为 declaration；新增 `test_id_photo_outfit.py` 登记 declaration（现 12 项）。**同一教训再次印证：按「测试是否读本包节点声明」判层级。**

四道门全绿；真机两条 STRING 链 `status=success`，拼版链命中节点自身「正面蒙版无前景像素」业务校验（测试 mask 不符合预期，非迁移问题）。备份 `backup/v3-migration-batch3h/`。

### 批 3-I（2026-12-04）：自定义 hidden widget + display_mode + 类级打桩测试

迁移 `QG_IDPhotoCrop`（14 控件 / 5 输出 / 中文 BOOLEAN label / 5 条有效 OUTPUT_TOOLTIPS）与 `QG_MarriageCloth`（5 控件 / `display:"number"` / hidden 两键）。三个新口径：

- **`display:"number"` → `io.Int.Input(display_mode=io.NumberDisplay.number)`**。V3 的 `Int.Input` 没有 `display` 参数；`NumberDisplay` 枚举的 `number`/`slider`/`gradient_slider` 在 `GET_NODE_INFO_V1()` 里还原为 V1 的 `display` 字段，契约零漂移。
- **自定义 hidden 声明**：`io.Hidden` 枚举只列 ComfyUI 内建变量，`QG_MarriageCloth` 的 `cloth_name` 是前端 `addWidget("text","cloth_name")` 写的自定义 widget。V3 的 `get_v1_info` 只按 `hidden.name` / `hidden.value` 生成 V1 视图，故用带这两个属性的轻量 stub 对象声明；并开 `accept_all_inputs=True`，让前端写入的值作为普通 input 进入 `execute`（否则不在 required/optional 里的键会被丢弃）。真机对照实验证实透传：`cloth_name="01.jpg"` 与空值（同为 `image_index=999`）输出图平均像素差 27.7、md5 不同。
- 🔴 **类级打桩**：V3 的 `execute` 是 classmethod，内部 `cls()` 新建实例再调原方法，测试给**实例**打的桩会丢失。`test_id_photo_crop_pad` 因此从 V1 全过变成 3 项数值失败（走了真实人脸检测）。改为 `cls._detect_with_shrink = staticmethod(lambda ...)` 后 46 项全过。此坑契约门/哨兵都查不出（只读声明），与批 3-E 的实例不可变坑同类。

四个测试（`test_id_photo_crop_alpha` / `test_id_photo_crop_pad` / `test_marriage_cloth` / `test_face_tilt_roll`）切契约层并登记 declaration，哨兵现 16 项。`len(NodeOutput)` 不支持，测试改 `len(list(out))`。四道门全绿，真机两条链 `status=success`。备份 `backup/v3-migration-batch3i/`。

### 批 3-J（2026-12-04）：模型类节点收尾 + 声明敏感测试再登记

迁移 `QG_BEN3RemoveBackground`（9 控件 / 2 输出 / 动态模型下拉）、`QG_BiRefNet`（10 控件 / 8 可选 / 18 项模型下拉 / 3 输出）、`QG_GoogleTranslate`（4 控件 / 106 项语言下拉 × 2）。这三个是批 3 最后一批「带模型/网络依赖」的节点，迁移本身无新形态，但确认了两点：

- **动态下拉只在 `define_schema()` 里现算，基准仍零漂移**：BEN3 的 `options=list(_list_available_models())` 会扫本机模型目录（真机 8177 列出 5 项本地权重 + 3 个 auto 预设），BiRefNet 的 `options=list(MODEL_CONFIG.keys())` 固定 18 项。契约基准记录的是迁移当时的下拉快照，真机随模型目录变动属正常；契约门比对的是同一环境下的 V1/V3 两侧归一视图，不是绝对列表。
- **V3 节点的方法保留实例形态**：三个节点的 `run` / `translate_text` 原方法逐字不动，`execute` 用 `cls().原方法(...)` 转发。专属测试里 `node_cls().translate_text(...)` 直接调实例方法照旧可用（classmethod 经实例访问时 `cls` 自动绑定，批 3-E 已记）。

**两个专属测试补登记**（同一教训第三次）：`test_ben3.py` 与 `test_google_translate.py` 都直接读 `INPUT_TYPES()/RETURN_TYPES/FUNCTION`，是声明敏感型却漏在哨兵台账外；本批切到 `inputs_v1()/outputs_of()/as_v1` 并登记 declaration，台账现 18 项。`test_ben3.py` 的「释放显存节点是输出节点」改查 `GET_SCHEMA().is_output_node`。

四道门全绿：契约 32 节点差异 0；哨兵 18 项；解包 31 项（30 个 V3 类）；p2 201 项。专属：ben3 40 项、google_translate 全过、birefnet_precision 40 项、p1_robustness 34 项。

真机 8177：`/object_info` 三节点控件顺序/输出名/下拉全对；四条 `/prompt` 链全部 `status=success`——GoogleTranslate（manual 直通）、BEN3Unload（output node 空输入）、BEN3RemoveBackground（本地 `ben3.safetensors`，`qgmp_b3j_ben3_*.png`）、BiRefNet（`BiRefNet_lite` 走历史 RMBG 缓存，`qgmp_b3j_bref_*.png`）。已停 8177，8188（pid 33652）未动。备份 `backup/v3-migration-batch3j/`。

### 批 3-K（2026-12-04）：V1→V3 迁移收官（32/32）

迁移 `QG_MultiPhotoSheet`（11 控件 / 4 输出 / 3 个 optional）与 `QG_QwenTextEncode`（19 控件 / 4 输出含自定义 `QWEN_IMAGE_21_GH_RESTORE_INFO` / 10 个可选 image 插槽 / `dynamicPrompts`）。至此 32 个节点全部完成 V1→V3 迁移。

两个新形态：

- **`dynamicPrompts: true` → `io.String.Input(dynamic_prompts=True)`**。V3 参数名是 snake_case，兼容视图还原成 V1 的 `dynamicPrompts`，契约零漂移（独立探针确认）。
- **`**kwargs` 吸收的可选插槽**：`QG_QwenTextEncode.encode(..., **kwargs)` 用 `kwargs.get(f"image_{index:02d}")` 取 10 张参考图。V3 的 `execute(cls, **kwargs)` 可原样接住 ComfyUI 传入的全部输入（探针确认 19 参数都进 kwargs），再 `cls().encode(**kwargs)` 转发，原方法体逐字不动。`QG_MultiPhotoSheet` 的原 `execute` 按批 3-E 口径改名 `_execute_impl`，新 classmethod `execute` 转发；`test_multi_photo_sheet.py` 里 `cls().execute()` 经实例访问自动绑定 `cls`，但返回值是 `io.NodeOutput`（无 `len`），改用 `qg_v3_contract.run_node()` 折 tuple。

**两个专属测试补登记**：`test_multi_photo_sheet.py` 与 `test_qwen_text_encode.py` 都读本包声明（后者同时对照 GPL 参考源码，按批 3-F/3-H 口径仍属 declaration），切契约层并登记哨兵台账，现 20 项。`test_qwen_text_encode.py` 从运行真源目录跑时仍在 `comfy.quant_ops.ck` ImportError 处中断（既有环境项，两个 qwen 测试恒红），契约门 / 解包门 / 真机 `/prompt` 三重覆盖其 V3 形态。

四道门全绿：契约 32 节点差异 0；哨兵 20 项；解包 33 项（32 个 V3 类）；p2 201 项。专属：multi_sheet 35/35、edge_cases 43/43。

真机 8177：`/object_info` 两节点 11/19 控件顺序、`dynamicPrompts`、中文 COMBO、10 个 image_XX 插槽、自定义 info 输出类型全对；两条 `/prompt` 链 `status=success`——MultiPhotoSheet 三帧拼版出图（`qgmp_b3k_mps_*.png`），QwenTextEncode 用真实 checkpoint 的 CLIP + image_01 执行到 `info` 输出。已停 8177，8188（pid 33652）未动。备份 `backup/v3-migration-batch3k/`。

**全量测试（批 3-J + 3-K 收官后）**：44 个测试 → 40 通过 / 0 失败 / 4 exit2。4 个 exit2 均为工作区仓库缺 Goohaitools-comfyui GPL 参考源码（按项目纪律缺参考即 exit=2，不静默 SKIP）：`test_id_photo_prompt` / `test_photo_sheet_mixed` / `test_qwen_prompt_optimizer` / `test_qwen_text_encode`。从运行真源目录（有参考源码）跑时，前三个通过、`test_qwen_text_encode` 在 `comfy.quant_ops.ck` ImportError 处中断（既有环境红）。**零迁移相关失败。**

### 批 3-L（2026-12-04）：#226 收尾 —— 输出提示从无效写法改为 V3 `tooltip=`

迁移期冻结的最后一条遗留（ISSUES #226）：`QG_IDPhotoParams` / `QG_IDPhotoSizePicker` / `QG_PortraitMatte` 三个节点在 V1 时代把输出提示写成了 `RETURN_TOOLTIPS`，而 ComfyUI 的 `server.py` 与 `comfy_types/node_typing.py` 只认 `OUTPUT_TOOLTIPS`，所以真机 `/object_info` 的 `output_tooltips` 恒为空、前端从不显示提示。

V3 侧不必改属性名，直接用各输出类型的 `tooltip=` 参数 —— `io.Custom(...).Output`、`io.Int.Output`、`io.String.Output`、`io.Combo.Output`、`io.Image.Output`、`io.Mask.Output` 的签名都带 `tooltip`（独立探针确认六种类型都能进 `GET_NODE_INFO_V1()['output_tooltips']`）。文案逐字沿用原 `RETURN_TOOLTIPS` 原文，12 条提示按 5 / 4 / 3 落到各自槽位。

**基准口径变更，按流程重录**：三节点 `output_tooltips` 从 `[]` 变为中文列表。先 `--check` 确认漂移精确命中三个节点（`FAIL 契约变化 <节点> ['output_tooltips']`，无第二字段），再 `--snapshot` 重录，`--check` 回到 32 节点差异 0 —— 其余 29 节点零漂移。`tests/v3_baseline.json` 属工作区未追踪文件（`??`），故无 git diff 可看，靠 `--check` 前后对照守住范围。

**两个专属测试的断言改写**：原来写的「输出提示仍为空（RETURN_TOOLTIPS 无效写法）」是在守错误行为，改成三查 —— 条数（5 / 4）、全部非空中文（`not t.isascii()`，防恒等英文占位）、关键槽关键词（`像素宽` / `#RRGGBB` / `预设`）。

四道门全绿：契约 32 节点差异 0；哨兵 20 项；解包 33 项（32 个 V3 类）；p2 201 项。专属：`test_id_photo_params_color` 55/55、`test_id_photo_size_picker` 55/55、`test_id_photo_crop_alpha` 59/59（尾部 mediapipe 退出期 traceback 是噪声，exit=0）、`test_edge_cases` 43/43。

真机 8177：`/object_info` 三节点 `output_tooltips` 分别为 5 / 4 / 3 条中文，顺序与 `output_name` 对齐；`QG_IDPhotoSizePicker(preset=1inch) → QG_IDPhotoParams(preset/dpi 串接) → PreviewAny ×2` 链 `status=success`，证明只动了声明层、execute 转发未受影响。已停 8177，8188（pid 33652）未动。备份 `backup/v3-migration-batch3l/`。

至此 V1→V3 迁移与迁移期冻结项全部收清，无遗留待修条目（#102–#105 需真实外部资源或人工判断，不属代码缺陷）。

**全量测试（批 3-L 后）**：44 个测试 → 40 通过 / 0 失败 / 4 exit2，与批 3-J/3-K 收官时完全一致（同样 4 个：`test_id_photo_prompt` / `test_photo_sheet_mixed` / `test_qwen_prompt_optimizer` / `test_qwen_text_encode`，均为工作区缺 Goohaitools 参考源码或 `comfy.quant_ops.ck` 环境项）。**#226 改动零回归。**

### 移除独立释放显存节点（2026-12-05，V3 迁移后）

应用户要求移除 `QG_BEN3UnloadModels`（"QG BEN3 释放显存"）。功能已由主节点 `QG_BEN3RemoveBackground` 的 `keep_model_loaded=False` 完整承担（复用同一 `_unload_all_models()`：全部 runner 移回 CPU + 清空缓存字典 + 清显存），故不再需要独立节点。

连带改动：`qg_ben3_node.py` 删类与映射；两份词表 + `web/qg_i18n.js` 删词条；`tests/v3_baseline.json` 用 `--snapshot` 重录为 **31 节点**（节点条目删除 + tooltip 文案变更，无额外漂移）；README / SOURCE-NOTES / THIRD-PARTY-NOTICES / DEVELOPMENT 文件清单同步；7 个测试文件的「32 节点」断言改为 31。**注意：引用 `QG_BEN3UnloadModels` 的旧工作流加载时会提示节点缺失，需用主节点开关替代。**

### 新增截图等价水印节点（2026-12-05）

用户截图要求写一个与 HivisionIDPhotos「添加水印」等价的节点。新增 `QG_TextWatermark`（显示名「QG 添加水印」，保留本包 QG 前缀；模块 `text_watermark_node.py`），不占用已被 QG-tools 使用的 `QG_AddWatermark` key。参数名、默认值与范围对齐截图/参考节点：输入图像 + 水印文字 + 文本颜色 + 文本大小 + 文本不透明度（0–1） + 文本角度 + 文本间距，输出同尺寸 RGB 图。四个数值控件用 V3 `display_mode=io.NumberDisplay.slider` 声明成滑块，与原节点 `"display":"slider"` 一致。

实现独立编写：文字画成透明单元，按隔行错位铺到覆盖对角线的正方画布，整张旋转后按 alpha 合成；字体复用本包随包 OFL 中文字体，未复制参考插件源码或字体。额外支持 RGBA 白底合成、多行文字与空 batch。契约基准按流程用 `--snapshot` 重录为 32 节点；两套词表、README、SOURCE-NOTES、THIRD-PARTY-NOTICES 及散落计数断言同步。

### 新增轻量超分节点 QG_LightImageSR（2026-12-06）

用户要求「写一个」Kandinsky ImageSR 2.0 的等价节点，经两轮确认选定「不搬代码，独立轻量实现」。新增 `QG_LightImageSR`（`light_imagesr_node.py`），接口保留 x1/x2/x4 + creativity(0–8) + low_vram/full_gpu，底层换成 ComfyUI 自带的 spandrel + `comfy.utils.tiled_scale` 判别式超分，模型从 `upscale_models` 列（ESRGAN / RealESRGAN / OmniSR 等）。

🔴 未复制 Kandinsky `_upstream` 运行时任何一行；未使用其 8.1 GB DiT/FLUX 权重；本机 GTX 1650（SM 7.5）可跑。creativity 映射为「模型输出与原图插值基线的混合权重」（0 保真 / 8 纯模型）。x1 = 模型放大后降采样回原尺寸。支持 RGBA（alpha 单独插值）、空 batch、模块级模型缓存（路径 + mtime_ns + size，上限 3）。

契约基准按流程 `--snapshot` 重录为 **33 节点**；两套词表、README、SOURCE-NOTES 及散落计数断言同步；pyproject 描述 34→35（后端 33 + 前端 2 虚拟节点）。

### 新增官方 Kandinsky 超分节点 QG_KandinskyImageSR（2026-12-06）

用户要求「在写一个 Kandinsky 的」，经多轮确认选定「自己写代码、架构逐 key 对齐以加载官方 8.1 GB 权重」的**完整版**（含量化与加速），节点 key `QG_KandinskyImageSR` / 显示名「QG Kandinsky 超分」。

- 新增 `kandinsky_isr/` 子包（9 个模块）：`transformer.py`（baked DiT，757 key 对齐）、`pipeline.py`（单步 flow + 边界窗分块）、`packed.py`（单文件/目录权重）、`quantization.py`（GGUF/ConvRot/FP8）、`runtime.py`（设备/生命周期/双卡）、`tiling.py` / `image_processor.py` / `attention.py` / `cpu_compat.py` / `png.py`。全部独立编写，底层积木调用 diffusers 的 Kandinsky5* 公开类。
- 🔴 加载官方权重的硬契约：类名 `KandinskyImageSRBakedTransformer3DModel`、`@register_to_config` 参数、子模块层级与命名、`_keep_in_fp32_modules`、config 字段、metadata key、timestep 校准表、量化张量布局。任一改动都会让 `load_state_dict(strict=True)` 失败。
- ✅ 地基验证：`tests/kandinsky_official_keys.json` 保存官方 state_dict 的 757 key+形状基准；`test_kandinsky_isr.py` 用它与自写模型逐项比对，结果 0 缺失/0 多余/0 形状不符。测试只读基准、不实例化官方模型（两个 50 层模型同时驻留会 segfault）。专项测试 **20/20**。
- 契约基准按流程 `--snapshot` 重录为 **34 节点**；两套词表、README、SOURCE-NOTES、THIRD-PARTY-NOTICES、pyproject 描述 35→36 及散落计数断言（33→34）同步。
- 🔴 验证边界：本机 GTX 1650（CC 7.5）被官方 `_cuda_device` 硬性拒绝，且无 8.1 GB 权重；portable 环境 diffusers 因 `huggingface_hub` 版本冲突无法 import。故只完成静态对齐/导入/契约门/专项测试，**未做端到端真跑**。量化依赖 gguf/torchao/flash-attn/triton 本机缺失，对应分支只静态验证。
- 🔴 与 `QG_LightImageSR`（轻量判别式、Turing 可跑）并存，不互相替代。仍未 commit/发布。
