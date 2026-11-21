"""N-gram 哈希定址记忆：地址 = 最近 K 个 token id 的滚动哈希（确定性、可预取）。

动机（2026-11-21 探针）：
 - 同位置注入有效（d=0 时 4096 幅度 → 99%）；跨位置搬运为 0（d=1/2/3 全 0）��
 - 学习型查询在答案位拿不到实体身份（路由塌缩到 108 格）。
因此把地址从"隐状态"换成"最近 K 个 token 的哈希"：答案位的窗口里含实体 id，
地址天然带身份；读与注入在同一位置，不需要注意力搬运；哈希可预先计算 → 可预取。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NGramMemory(nn.Module):
    def __init__(self, d_model, n_buckets=65536, k=4, d_v=512):
        super().__init__()
        self.n_buckets = n_buckets
        self.K = k
        self.values = nn.Parameter(torch.empty(n_buckets, d_v))
        self.output = nn.Linear(d_v, d_model)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.normal_(self.values, std=d_v ** -0.5)
        nn.init.normal_(self.output.weight, std=0.02)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)   # 出生安静
        self.last_buckets = None

    def buckets(self, tokens):
        """(B,T) int64 -> (B,T) 桶号，滚动哈希，确定性。"""
        B, T = tokens.shape
        b = torch.zeros(B, T, dtype=torch.long, device=tokens.device)
        for j in range(self.K):
            if j == 0:
                shifted = tokens
            else:
                shifted = F.pad(tokens[:, :T - j], (j, 0), value=0)
            b = (b * 1000003 + shifted) % self.n_buckets
        return b

    def forward(self, h, tokens, ablate=False):
        b = self.buckets(tokens)                       # (B,T)
        idx = b.reshape(-1)
        v = self.values[idx].reshape(*h.shape[:-1], self.values.shape[1])  # (B,T,d_v)
        g = torch.sigmoid(self.gate(h))
        out = g * self.output(v)
        if ablate:
            out = out * 0
        self.last_buckets = b.detach()
        self.last_gate_mean = g.detach().mean().item()
        return h + out
