# -*- coding: utf-8 -*-
"""QG_FaceComparator —— 人脸比对（两张图是否为同一人）。

来源：合并自用户自有插件 ComfyUI-QG-FaceCompare v0.1.0（该插件为自写等价
节点，参考 ComfyUI-Face-Comparator 的功能契约，不复制其源码）。本文件在合并
时按本包规范做两处适配：V1 → V3 声明层，DESCRIPTION 改英文 ASCII；算法主体
逐字保留，不改动行为口径。

实现要点（原插件自写）：
  - 模型懒加载 + 单例 + 线程锁，避免 ComfyUI 启动时阻塞下载 buffalo_l；
  - 自动探测 ONNX Runtime provider（有 CUDA 用 GPU，否则 CPU）；
  - 多张人脸时取检测框面积最大的一张，而非简单取第一张；
  - 显式余弦相似度（含零向量防护与数值裁剪）；
  - 在原版两个输出之外，补充 similarity(FLOAT) 数值输出。

依赖 insightface / onnxruntime / cv2 为重依赖：__init__.py 用独立 try/except
隔离，缺依赖时只少这一个节点，不拖垮整包。模型缓存放模块级 —— V3 节点被
lock_class 锁住 __setattr__，禁止实例状态。
"""

from __future__ import annotations

import threading

import numpy as np
import torch

from comfy_api.latest import io

_MODEL_NAME = "buffalo_l"
_DET_SIZE = (640, 640)

# 模型单例：(FaceAnalysis, ctx_id)。首次 compare 时才初始化。
_app = None
_app_lock = threading.Lock()


def _runtime_providers():
    """探测本机 ONNX Runtime 可用 provider，优先 GPU，返回 (providers, ctx_id)。"""
    try:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    except Exception:
        available = []
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
    return ["CPUExecutionProvider"], -1


def _get_app():
    """单例 + 懒加载，首次比对时才初始化模型，避免启动阻塞。"""
    global _app
    if _app is None:
        with _app_lock:
            if _app is None:
                import insightface

                providers, ctx_id = _runtime_providers()
                analyzer = insightface.app.FaceAnalysis(
                    name=_MODEL_NAME,
                    root="~/.insightface",
                    providers=providers,
                )
                analyzer.prepare(ctx_id=ctx_id, det_size=_DET_SIZE)
                _app = (analyzer, ctx_id)
    return _app


def _to_bgr(image):
    """ComfyUI IMAGE [B,H,W,C] float RGB -> OpenCV BGR uint8，取批次首帧。"""
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"期望 torch.Tensor 图像，收到 {type(image).__name__}")
    if image.ndim != 4:
        raise ValueError(f"期望 4 维 [B,H,W,C]，实际 {tuple(image.shape)}")
    if image.shape[0] == 0:
        raise ValueError("图像 batch 为空（batch=0），无法比对。")
    frame = image.detach().cpu()[0]
    rgb = frame.numpy()
    # 清洗 NaN/Inf：clip 不去 NaN，直接 astype 会报警告并产生未定义值
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    rgb8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    import cv2

    return cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)


def _pick_face(faces):
    """多张人脸时取检测框面积最大的一张；无脸返回 None。"""
    if not faces:
        return None

    def area(face):
        x1, y1, x2, y2 = face.bbox[:4]
        return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))

    return max(faces, key=area)


def _cosine_similarity(a, b):
    """显式余弦相似度，带零向量防护与数值裁剪到 [-1, 1]。"""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size == 0 or va.size != vb.size:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


class QGFaceComparator(io.ComfyNode):
    """V3 节点：比较两张图中最大人脸是否为同一人。"""

    CATEGORY = "QG 工具"
    DESCRIPTION = (
        "Compare the largest faces in two images to decide whether they are "
        "the same person. Based on InsightFace embedding cosine similarity "
        "with an adjustable threshold; outputs a text verdict, a boolean "
        "result and the numeric similarity score."
    )

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_FaceComparator",
            display_name="QG 人脸比对",
            category=cls.CATEGORY,
            description=cls.DESCRIPTION,
            inputs=[
                io.Image.Input("image1", tooltip="第一张图，取检测框面积最大的人脸。"),
                io.Image.Input("image2", tooltip="第二张图，取检测框面积最大的人脸。"),
                io.Float.Input(
                    "similarity_threshold",
                    default=0.65,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="相似度阈值：余弦相似度严格大于该值判定为同一人。",
                ),
            ],
            outputs=[
                io.String.Output("text", tooltip="文字结论与相似度、阈值。"),
                io.Boolean.Output("is_same_person", tooltip="是否同一人。"),
                io.Float.Output("similarity", tooltip="余弦相似度数值，范围 -1~1。"),
            ],
        )

    @classmethod
    def execute(cls, image1, image2, similarity_threshold):
        return io.NodeOutput(*cls().compare(image1, image2, similarity_threshold))

    def compare(self, image1, image2, similarity_threshold):
        """比对主体；不写 self 属性 —— V3 节点禁止实例状态。"""
        app, _ctx_id = _get_app()
        face_a = _pick_face(app.get(_to_bgr(image1)))
        face_b = _pick_face(app.get(_to_bgr(image2)))
        if face_a is None:
            return ("错误：第一张图片未检测到人脸。", False, 0.0)
        if face_b is None:
            return ("错误：第二张图片未检测到人脸。", False, 0.0)

        score = _cosine_similarity(
            face_a.normed_embedding, face_b.normed_embedding
        )
        threshold = float(similarity_threshold)
        is_same = bool(score > threshold)
        if is_same:
            text = f"结果：同一人\n(相似度: {score:.4f} > 阈值: {threshold:g})"
        else:
            text = f"结果：不是同一人\n(相似度: {score:.4f} <= 阈值: {threshold:g})"
        return (text, is_same, score)


NODE_CLASS_MAPPINGS = {"QG_FaceComparator": QGFaceComparator}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_FaceComparator": "QG 人脸比对"}
