"""QG_TextWatermark - 截图里「添加水印」的等价实现。

参数口径参考 HivisionIDPhotos-ComfyUI 的 ``AddWaterMarkNode``：一张图、一段
文字、颜色、字号、0~1 不透明度、角度、间距，输出一张同尺寸 RGB 图。效果是
把文字平铺到一张正方画布上，整张画布旋转后居中盖到底图上。

实现是独立写的：不读、不复制参考插件的源码或字体；中文字体走本包随包的
OFL 字体发现逻辑。与参考节点相比，这里额外支持 RGBA 输入和空 batch。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from comfy_api.latest import io

from .id_photo_crop_node import parse_color
from .photo_sheet_node import DEFAULT_FONT, font_choices, load_font


def _to_pil_rgb(frame) -> Image.Image:
    """把 ComfyUI 的一帧图像转成 RGBA PIL 图；4 通道按白底压平。"""
    arr = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    arr = np.clip(np.asarray(arr, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, "L").convert("RGBA")
    channels = arr.shape[2] if arr.ndim == 3 else 1
    if channels == 1:
        return Image.fromarray(arr[..., 0], "L").convert("RGBA")
    if channels == 2:
        return Image.fromarray(arr[..., 0], "L").convert("RGBA")
    if channels == 3:
        return Image.fromarray(arr[..., :3], "RGB").convert("RGBA")

    rgba = Image.fromarray(arr[..., :4], "RGBA")
    # 透明像素在参考节点里会被当成黑色；这里按白纸合成，证件照更自然。
    paper = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    paper.alpha_composite(rgba)
    return paper


def _text_tile(text, font, color_rgb, opacity, spacing):
    """画一个带透明边距的文字单元，实际像素按 opacity 转成 alpha。"""
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(probe)
    if "\n" in text:
        bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=4)
    else:
        bbox = draw.textbbox((0, 0), text, font=font)
    width = max(1, bbox[2] - bbox[0] + 4)
    height = max(1, bbox[3] - bbox[1] + 4)

    tile = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    alpha = int(round(max(0.0, min(1.0, float(opacity))) * 255.0))
    tile_draw = ImageDraw.Draw(tile)
    pos = (2 - bbox[0], 2 - bbox[1])
    fill = (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]), alpha)
    if "\n" in text:
        tile_draw.multiline_text(pos, text, font=font, fill=fill, spacing=4)
    else:
        tile_draw.text(pos, text, font=font, fill=fill)
    return tile


def _tiled_layer(width, height, tile, angle, spacing):
    """在覆盖整图对角线的正方画布上隔行错位平铺，再整体旋转。"""
    side = max(1, int(math.hypot(width, height)))
    layer = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    step_x = max(1, tile.width + int(spacing))
    step_y = max(1, tile.height + int(spacing))

    row = 0
    y = 0
    while y < side:
        # 奇数行左移半格，斜着看才是连续的水印网，而不是整齐方阵。
        x = -int(step_x * 0.5) if row % 2 else 0
        while x < side:
            layer.paste(tile, (x, y))
            x += step_x
        y += step_y
        row += 1
    return layer.rotate(float(angle), resample=Image.BICUBIC)


class QGTextWatermark(io.ComfyNode):
    CATEGORY = "QG 工具"

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_TextWatermark",
            display_name="QG 添加水印",
            category=cls.CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.String.Input("text", default="仅限办理驾驶证使用", multiline=True,
                    tooltip="水印文字，可以写多行。"),
                io.String.Input("text_color", default="#FFFFFF",
                    tooltip="文字颜色，支持 #RRGGBB、#RGB、gray、r,g,b。"),
                io.Int.Input("text_size", default=100, min=10, max=100, step=1,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="字号，像素。数值越大文字越大。"),
                io.Float.Input("text_opacity", default=1.0, min=0.0, max=1.0,
                    step=0.01, display_mode=io.NumberDisplay.slider,
                    tooltip="不透明度，0 完全透明，1 完全不透明。"),
                io.Int.Input("text_angle", default=30, min=0, max=360, step=1,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="整张水印网的旋转角度，单位是度。"),
                io.Int.Input("text_space", default=200, min=10, max=200, step=1,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="相邻水印单元之间的空白，像素。调小更密。"),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, image, text, text_color, text_size, text_opacity,
                text_angle, text_space):
        return io.NodeOutput(*cls().add_text_watermark(
            image, text, text_color, text_size, text_opacity, text_angle,
            text_space))

    def add_text_watermark(self, image, text, text_color, text_size,
                           text_opacity, text_angle, text_space):
        opacity = float(text_opacity)
        size = max(1, int(text_size))
        spacing = max(0, int(text_space))
        batch = image if image.dim() == 4 else image.unsqueeze(0)
        if int(batch.shape[0]) == 0:
            return (torch.empty(
                (0, int(batch.shape[1]), int(batch.shape[2]), int(batch.shape[3])),
                dtype=torch.float32),)

        choices = font_choices()
        wanted = choices[1] if len(choices) > 1 else DEFAULT_FONT
        face, used = load_font(wanted, size)
        color = parse_color(text_color, "Text color")
        content = "" if text is None else str(text)

        outs = []
        for index in range(int(batch.shape[0])):
            base = _to_pil_rgb(batch[index])
            if content and opacity > 0:
                tile = _text_tile(content, face, color, opacity, spacing)
                layer = _tiled_layer(base.width, base.height, tile,
                                     text_angle, spacing)
                base.paste(layer,
                           (int((base.width - layer.width) / 2),
                            int((base.height - layer.height) / 2)),
                           layer.split()[3])
            outs.append(np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0)

        print("[Text Watermark] %d 帧 | 文字 %r | 字体 %s | %d px | 角度 %s° | "
              "不透明度 %.2f | 间距 %d px"
              % (len(outs), content.splitlines()[:1][0] if content else "",
                 used, size, text_angle, opacity, spacing))
        return (torch.from_numpy(np.stack(outs, axis=0)),)


NODE_CLASS_MAPPINGS = {"QG_TextWatermark": QGTextWatermark}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_TextWatermark": "QG 添加水印"}
