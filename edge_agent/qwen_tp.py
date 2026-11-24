"""Qwen + TP：在第 L 层注入表行（残差），冻结表和基座，只训练门的开合。"""
import json, math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class TPInjector:
    """挂在第 L 层输出上：对指定位置注入对应表行。"""

    def __init__(self, table_rows, log_gate=torch.tensor(-2.0), scale=1.0):
        self.rows = table_rows          # (N, d) fp32/bf16
        self.log_gate = nn.Parameter(log_gate)
        self.scale = scale
        self.pos_rows = None            # list[(pos, row_idx)] 每次 forward 前设置

    def to(self, device):
        self.rows = self.rows.to(device)
        return self

    def __call__(self, module, inputs, output):
        if not self.pos_rows:
            return output
        h = output[0] if isinstance(output, tuple) else output
        g = torch.sigmoid(self.log_gate)
        delta = torch.zeros_like(h)
        for pos, rid in self.pos_rows:
            if pos < 0 or pos >= h.shape[1]:
                continue
            v = self.rows[rid].to(h.dtype).to(h.device)
            v = F.layer_norm(v, (v.shape[-1],))
            rms = h[:, pos].pow(2).mean(-1, keepdim=True).sqrt()
            delta[:, pos] = delta[:, pos] + g * self.scale * v.unsqueeze(0) * rms
        out = h + delta
        if isinstance(output, tuple):
            return (out,) + output[1:]
        return out
