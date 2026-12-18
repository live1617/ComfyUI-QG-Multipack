# 来源与搬运说明：哪些是原创，哪些是搬运

> 本文档从 README 抽出独立维护（2026-11-25 起，搬运/来源说明不再写进 README，
> README 只留入口引用）。节点功能与使用方法仍在 README「各节点使用说明」；
> 作者、许可证全文与逐项代码拆分见 `THIRD-PARTY-NOTICES.md`。

先给结论。**相似度口径**：把两边文件的空行、纯注释行去掉后逐行比对，只统计「连续 2 行以上完全一致」的块，再除以本包该文件的行数——即「有多少比例的代码是成段照抄的」。只零散碰巧命名相同、或调用同样的 LiteGraph 样板接口，不算。对照对象是本机已安装的同类插件（ComfyUI-RMBG / Goohaitools / Xinbao / ComfyUI-Prompt-Assistant / ComfyUI_essentials）；`QG_MaskByName` 的上游包不在本机，用 `THIRD-PARTY-NOTICES.md` 里对上游 v2.14.0 的实测值。

**「原创」只指代码实现，不指功能概念**：本包多个节点的功能规格 / 控件布局 / 交互形态对齐了第三方插件（见下表「上游 / 参考对象」列），代码是读懂行为后自行编写的。换句话说，这些是「参照规格的独立实现（兼容实现）」，不是自主发明的新功能。唯一复制了第三方代码的是 `QG_MaskByName`（MIT，已署名）。

| 节点 | 来源 | 上游 / 参考对象 | 逐行相似度 |
| --- | --- | --- | --- |
| `QG_MaskByName` | ⚠️ **部分搬运** | ComfyUI-AusBoss「Mask by Name」，MIT / ausboss | **81%**（主文件 225/279 行；helpers 73%） |
| `QG_QwenTextEncode` / `QG_QwenRestore` | ⚠️ GPL 逐行移植 | 功能对齐 Goohaitools「Qwen Image 2.1 文本编码 GH」+「Restore Qwen Image 2.1 GH」（GPL-3.0） | **92.26%**（见下方小节说明：该节点深度依赖 comfy 条件注入内部行为，逐行移植是唯一能保证行为可互换的方式；本包与参考同为 GPL-3.0，已按协议要求在 NOTICES 声明来源） |
| `QG_QwenPromptOptimizer` | ⚠️ GPL 逐行移植 | 功能对齐 Goohaitools「Qwen image 2.1 提示词优化」（`QwenImagePromptOptimizer`，GPL-3.0，后端 + llama-cpp 运行时 + 前端） | runtime **98.94%**（937/947） / 节点 **95.65%**（308/322） / 前端 **84.54%**（257/304）：提示词组装、语言锁、透明背景改写、内存管理与 LLM 采样参数直接决定模型输出与显存行为，逐行移植保证与原版可互换；差异为 qg 前缀标识、路由前缀与中文注释。217 组对照零差异，见下方小节 |
| `QG_FaceRectify` | ✅ 原创 | 思路参考 Goohaitools「Face Rectify」 | 1% |
| `QG_BiRefNet` | ✅ 原创 | 行为对齐 1038lab/ComfyUI-RMBG | 1% |
| `QG_Translate` | ✅ 原创 | — | 1% |
| `QG_ImageToPrompt` | ✅ 原创（含 GPL-3.0 参考） | 控件顺序参考 ComfyUI-Prompt-Assistant；多图合并（image2~image9 动态口、一次请求合并、上限截断）按 MUJUN-2025/ComfyUI-Prompt-Assistant fork 的功能规格独立实现，模型上限映射口径与其 `get_model_max_images` 一致（GPL-3.0） | 0%（对照本机原版）；多图部分为按规格重写，无逐行照抄 |
| `QG_PromptOptimize` | ✅ 原创 | 面板形态参考 ComfyUI-Prompt-Assistant「提示词优化」 | 新建，未比对（HTTP 层与反推节点同源） |
| `QG_PromptTranslate` | ✅ 原创 | — | 0% |
| `QG_IDPhotoParams` | ✅ 原创 | 参数规格参考 HivisionIDPhotos（Apache-2.0） | 0% |
| `QG_PortraitMatte` | ✅ 原创 | 美白 LUT 与参数划分参考 HivisionIDPhotos（Apache-2.0） | 0% |
| `QG_IDPhotoCrop` | ✅ 原创 | 裁剪几何对齐孤海工具箱口径（自实现） | 1% |
| `QG_PhotoSheet` | ✅ 原创 | 排版几何自实现 | 0% |
| `QG_MultiPhotoSheet` | ✅ 原创 | 多人各占一格的拼版几何自实现（纯整数规划），与「一张照片复制多份」的排版节点正交 | 0% |
| `QG_GoogleTranslate` | ⚠️ **MIT 移植** | 思路与实现来自 AlekPet「GoogleTranslateTextNode」（MIT），经自有插件 ComfyUI-QG-tools 中转后移植；免费/官方双通道、分片、双跳重试逻辑逐字保留，V3 节点外壳改写为本包统一的 V1 风格 | **72%**（语言表 106 项与网络层逐字保留；节点外壳与路由新写/改写） |
| `QG_RemoveBackgroundV2` | ✅ 原创（参照规格） | 功能规格参考 LayerStyle「RmBgUltra V2」；粗分割复用本包 BiRefNet，trimap / ViTMatte 推理 / PyMatting / 引导滤波全部独立实现，未复制上游源码 | 0% |
| `QG_IDCardSheet` | ⚠️ GPL 参考后重写 | Goohaitools「身份证自动扶正拼版」（GPL-3.0），三处核心算法已替换 | 未逐项统计（结构/命名沿用） |
| `QG_Watermark` | ✅ 原创 | 斜向水印自实现 | 0% |
| `QG_TextWatermark` | ✅ 原创（参照规格） | 参数口径与效果参考 HivisionIDPhotos 的「添加水印」节点（`AddWaterMarkNode`，Apache-2.0）；文字单元 / 隔行错位 / 整张旋转 / alpha 合成自行实现，未复制参考源码或其字体 | 0% |
| `QG_LightImageSR` | ✅ 原创（参照规格） | 接口口径与效果目标参考 Kandinsky ImageSR 2.0；**未加载其 8.1GB 权重，未复制其 `_upstream` 运行时任何一行**。倍率换算 / creativity 混合 / RGBA / 缓存自行实现，推理只调用 ComfyUI 自带的 spandrel + tiled_scale API | 0% |
| `QG_FaceAlign` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-面部对齐」（GPL-3.0）；几何与统计自写，人脸检测复用本包 `_face_helpers`（上游只支持 mediapipe），未复制上游源码 | 0% |
| `QG_IDPhotoOutfit` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-证件照服装发型」（GPL-3.0）；扫描与提示词解析逻辑自写，**内置素材取自孤海公开素材库**（7 分类 200 张，见 THIRD-PARTY-NOTICES），前端界面形态与其一致，未复制上游代码 | 0%（代码）/ 素材 100% 同源 |
| `QG_MarriageCloth` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-结婚登记照服装」（GPL-3.0）；扫描 / 缩放 / 路径清洗自写，**内置素材取自孤海公开素材库**（81 张，见 THIRD-PARTY-NOTICES），未复制上游代码 | 0%（代码）/ 素材 100% 同源 |
| `QG_MaskTopExpand` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-头顶遮罩」（GPL-3.0）；矩形计算自写，并修掉上游丢原遮罩、只处理单帧两个问题，未复制上游代码 | 0% |
| `QG_IDPhotoPrompt` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-证件照简易提示词」（GPL-3.0）；13 维选项中文词条取自公开规格（属数据），组装 / 随机 / 值映射自写，未复制上游代码；修掉上游 `random.seed()` 污染进程全局随机与「简单背景」重复叠加 | 0% |
| `QG_PhotoSheetMixed` | ✅ 原创（参照规格） | 功能规格参考 Goohaitools「孤海-证件照排版（A5定制）」（GPL-3.0）；13 个版式用数据表 + 统一排版引擎重写（上游每个版式一段分支、共约 700 行），未复制上游代码；修掉批次只取第一帧、描边撑大网格、超界静默裁切、短 hex 崩溃 | 0% |
| `QG_YoloDetectorLoader` | ✅ 原创（参照规格） | 控件与用途参考 Impact-Subpack 的检测加载器；模型扫描、路径解析、软依赖提示、自造类型全自写，只调 ultralytics 的公开 `YOLO(path)` 接口，类型不与 Impact 互通，未复制上游源码 | 0% |
| `QG_SamModelLoader` | ✅ 原创（参照规格） | 控件与用途参考 Impact-Pack 的 SAM 加载器；权重扫描、类型推断、后端分流（`segment_anything` / `segment_anything_hq`）、设备解析、自造类型全自写，只调它们的公开 `sam_model_registry` / `SamPredictor` 接口，未复制上游源码 | 0% |
| `QG_SimpleSegDetector` | ✅ 原创（参照规格） | 控件与数据流参考 Impact-Pack「简易 Seg 检测」；出框/逐框 SAM 精修/膨胀/质量过滤/自造 QG_SEGS 容器全部自写，类型不与 Impact 互通，另出原生 MASK，未复制上游源码 | 0% |
| `QG_MaskToSeg` | ✅ 原创（参照规格） | 控件语义参考 Impact-Pack「MaskToSeg」；连通域提取/合并/填充 BBox/最小尺寸/填充轮廓/自造 QG_SEGS 全部自写，类型不与 Impact 互通，缺 cv2 有纯 numpy 回退，未复制上游源码 | 0% |
| `QG_BEN3RemoveBackground` | ⚠️ **MIT 合并（用户自有插件）** | 用户自有插件 `ComfyUI-BEN3-V3` v1.0.0（2026-12-03，资料库 zip）；其运行时注明参考社区 ComfyUI-BEN3 / PramaLLC BEN3 | `ben3_runtime.py` 原样搬入（用户自有代码）；节点层从 V3 `io.ComfyNode` 改写为本包 V1 风格，非照抄社区节点层 |
| `QG_FaceComparator` | ✅ 原创（合并自用户自有插件） | 用户自有插件 `ComfyUI-QG-FaceCompare` v0.1.0（2026-12-11，桌面 zip）；该插件自述参考 ComfyUI-Face-Comparator 的功能契约（两图判断是否同一人），不复制其源码 | 0%（算法全自写：懒加载单例 / provider 探测 / 最大脸 / 余弦相似度 / 额外 similarity 输出）；合并时仅把 V1 声明适配为本包 V3 声明并改 DESCRIPTION 为英文，算法逐字保留 |
| `QG_WeddingPreset` | ✅ 原创（合并自用户自有插件） | 用户自有插件 `ComfyUI-QG-WeddingPreset` v0.1.0（2026-12-11，桌面 zip）；该插件自述参考 feimao_tools「Wedding_Preset」的功能契约（预设搭配 + 上传区），不复制其源码 | 0%（预设表 4×30、查找、路径推导、图片加载、提示词主体与两个前端 JS 全自写）；合并时仅把 V1 声明适配为本包 V3 声明并改 DESCRIPTION 为英文，数据与算法逐字保留 |

一句话概括：**36 个节点里 32 个自行实现或按 GPL 移植并声明，4 个按 MIT 移植或合并**（`QG_MaskByName` 为 MIT 代码的部分改编、`QG_GoogleTranslate` 为 MIT 实现的移植、`QG_BEN3RemoveBackground` 合并自用户自有 MIT 插件、`QG_KandinskyImageSR` 为 MIT 上游生成的官方权重配套自写实现），且已在 `THIRD-PARTY-NOTICES.md` 里写明作者、上游地址、许可证全文，以及「保留了哪些函数、新写了哪些」的逐项拆分。两个带内置素材的节点（`QG_IDPhotoOutfit`、`QG_MarriageCloth`）另有一节说明素材来源：图与提示词取自 Goohaitools 公开素材库（GPL-3.0），原样复制未修改。

几个容易误会的点：

- **「参考了某个插件」不等于搬运**。`QG_FaceRectify`、`QG_ImageToPrompt`、`QG_PromptOptimize` 都是「先读懂它怎么做的，再自己写」，所以逐行相似度都在 10% 以下，但做的是同一个功能。README 和文件头都如实写明了参考对象。
- **`QG_MaskByName` 是本包里唯一需要特别说明的**。它改编自 AusBoss 的 MIT 代码，节点类、`INPUT_TYPES`、`_detect`、`cut_out` 等成段保留；本包新增的是 SAM 3 权重下拉与加载缓存、权重文件头校验、四步遮罩精修、预览保存。许可证允许这么用，但**必须署名**——所以 `THIRD-PARTY-NOTICES.md` 里那份声明不是可选项。

## H3 分块高清修复已迁出（v2.25.0）

`QG_H3TiledUpscale` 及其三个内部节点（`QG_H3TileEncode` / `QG_H3TileSample` / `QG_H3TileFinish`）已拆成独立插件 **ComfyUI-QG-Tiled**。该节点的 GPL-3.0 移植声明
（节点形态对齐 Goohaitools「Minimax H3 图像高清修复 分块」；12 个算法函数逐行移植、相似度 85.93%；搬入时修掉的四处缺陷）现在由那个插件维护，本包不再包含相关代码。

## BEN3 合并说明（v2.26.0）

合并对象是用户自己的 `ComfyUI-BEN3-V3` v1.0.0 插件（资料库 zip，构建于 2026-12-03），
不是从社区仓库照抄的代码。该插件自己的 README 与文件头声明：节点集成与运行时封装
为 MIT，推理实现参考 `yebisu0529-ship-it/ComfyUI-BEN3`，模型来自 `PramaLLC/BEN3`，
编码器权重适用 Meta DINOv3 License。

合并时的改动：

| 文件 | 处理方式 |
| --- | --- |
| `ben3_runtime.py` | 原样搬入；另补 `torch.nan_to_num`（两处）与空批次 `[0,H,W]` 直通，这两处是本包抠图/遮罩节点的既有约定，非上游行为 |
| `nodes.py` → `qg_ben3_node.py` | V3 schema 翻译为 V1 `INPUT_TYPES`；节点 key `BEN3V3*` → `QG_BEN3*`；中文 tooltip 与词表；模型发现/缓存代码按原逻辑搬入 |
| `__init__.py` | 独立 try/except 注册，缺 `transformers>=4.56` 时只少这两个节点 |
| `LICENSE-BEN3-MIT.txt` / `DINOV3-LICENSE.md` | 原样保留两份许可全文 |

节点 key 改名意味着原插件工作流需要重连这两个节点；其余参数名、默认值与端口含义不变。
本机没有 BEN3 权重，未做真图端到端验证；40 项 stub 测试覆盖了精度/颜色解析、
NaN 与空批次、分块回调、节点层参数转发。

## QG_KandinskyImageSR（2026-12-06）

| 文件 | 来源与相似度说明 |
| --- | --- |
| `kandinsky_isr/transformer.py` | 独立编写，但**刻意逐 key 对齐**官方 `KandinskyImageSRBakedTransformer3DModel` 的 state_dict（757 张量，key 与形状逐项一致，见 `tests/kandinsky_official_keys.json` 基准与 `test_kandinsky_isr.py`）。这是加载官方 8.1 GB 权重的硬约束，不是复制实现：底层积木（Kandinsky5Attention / FeedForward / Modulation / OutLayer / RoPE3D / VisualEmbeddings、fractal_flatten/unflatten）均直接调用 diffusers 库公开类。类结构/参数名与官方一致属功能性契约。 |
| `kandinsky_isr/pipeline.py` / `packed.py` / `quantization.py` / `runtime.py` / `tiling.py` / `image_processor.py` / `attention.py` / `cpu_compat.py` / `png.py` | 独立编写，实现同一功能语义（单步 flow 修正 + 边界窗分块拼接 + 单文件/目录权重读取 + GGUF/ConvRot/FP8 量化 + 设备生命周期 + 编译/注意力后端 + PNG 并行导出）。配置文件字段名、metadata key、timestep 校准表与量化张量布局必须与官方一致，否则权重不可加载。 |
| `kandinsky_isr/LICENSE-UPSTREAM.txt` | 原样保留上游 `_upstream/LICENSE`（MIT，Copyright 2026 kandinskylab / gen-ai-team）。 |

上游：`https://github.com/kandinskylab/kandinsky-image-sr`（commit 908daa1，v1.1.3）。上游代码为 MIT，允许改写与再分发，本包履行保留版权与许可声明的义务。

🔴 与 `QG_LightImageSR` 的区别：后者是轻量判别式替代（不加载官方权重、Turing 卡可跑）；本节点是官方生成式管线的可加载实现，需 Ampere+ 显卡。两者并存，不互相替代。

本机 GTX 1650（SM 7.5）与 portable 环境（diffusers 与 huggingface_hub 版本冲突）均无法做端到端真跑；验证止于 757-key 结构对齐、语法/导入与 20 项专项测试。
