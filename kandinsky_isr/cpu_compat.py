# -*- coding: utf-8 -*-
"""可选的 CPU 回退：BF16 密集算子在软件模拟时改走 FP32。

只影响前向算术，不改权重文件、不碰 CUDA、不改注意力后端选择。
"""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Bf16CpuCompatibility(TorchDispatchMode):
    """把 CPU 上的 BF16 mm/bmm/addmm/conv 临时提升到 FP32 计算后转回 BF16。"""

    _eligible = {
        torch.ops.aten.mm.default: (0, 1),
        torch.ops.aten.bmm.default: (0, 1),
        torch.ops.aten.addmm.default: (1, 2),
        torch.ops.aten.convolution.default: (0, 1),
    }

    def __init__(self):
        super().__init__()
        self.converted = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operands = self._eligible.get(func)
        if operands is not None and all(
            i < len(args) and isinstance(args[i], torch.Tensor)
            and args[i].device.type == "cpu" and args[i].dtype == torch.bfloat16
            for i in operands
        ):
            def convert(value):
                if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.bfloat16:
                    return value.to(dtype=torch.float32)
                return value

            with torch.autocast(device_type="cpu", enabled=False):
                result = func(*map(convert, args), **{k: convert(v) for k, v in kwargs.items()})
                self.converted += 1
                return result.to(dtype=torch.bfloat16)
        return func(*args, **kwargs)
