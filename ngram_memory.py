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
    def __init__(self, d_model, n_buckets=65536, k=4, d_v=512, scale_mode="residual", direct=False, row_gate=False, init_path="", freeze=False, gain=1.0, key_mode="window", freq_path=""):
        super().__init__()
        self.n_buckets = n_buckets
        self.K = k
        self.EOS = 50256
        self.MARK = 8460
        self.ATTR_BASE = 50200
        if key_mode == 'rare' and freq_path:
            import numpy as _np
            _r = torch.from_numpy(_np.load(freq_path)).long()
            self.register_buffer('freq_rank', _r, persistent=False)
        self.scale_mode = scale_mode
        self.direct = direct
        self.gain = float(gain)
        self.key_mode = key_mode
        self.W = 16
        self.row_gate = nn.Parameter(torch.full((n_buckets,), 0.0)) if row_gate else None
        self.values = nn.Parameter(torch.empty(n_buckets, d_v if not direct else d_model))
        self.output = None if direct else nn.Linear(d_v, d_model)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.normal_(self.values, std=d_v ** -0.5)
        if not direct:
            nn.init.normal_(self.output.weight, std=0.02)
            nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)
        if init_path:
            blob = torch.load(init_path, map_location="cpu", weights_only=False)
            assert blob["values"].shape == self.values.shape, (blob["values"].shape, self.values.shape)
            with torch.no_grad():
                self.values.copy_(blob["values"].float())
            print(f"[ngram] loaded constructed table: {init_path} filled={blob.get('filled')}", flush=True)
        if freeze:
            self.values.requires_grad_(False)
        self.last_buckets = None

    def buckets(self, tokens):
        """(B,T) -> (B,T) 桶号。key_mode='window'：K 步窗口哈希（EOS 锚定）；
        key_mode='rare'：取窗口内词频最低的 token（实体）当键，句式无关。"""
        B, T = tokens.shape
        if self.key_mode == 'marker':
            idx = torch.arange(T, dtype=torch.long, device=tokens.device)
            m2 = torch.where(tokens == self.MARK, idx, torch.full_like(idx, -1))
            cm = m2.cummax(dim=1).values
            prev = (cm - 1).clamp(min=0)
            last2 = cm.gather(1, prev)
            is_a = (tokens >= self.ATTR_BASE) & (tokens < self.ATTR_BASE + 16)
            a2 = torch.where(is_a, idx, torch.full_like(idx, -1))
            ca = a2.cummax(dim=1).values
            attr_val = tokens.gather(1, ca.clamp(min=0))
            b = attr_val.clone()
            for j in range(8):
                src = (cm - 1 - j).clamp(min=0)
                valid = ((cm - 1 - j) > last2) & (cm >= 0)
                val = torch.where(valid, tokens.gather(1, src), torch.full_like(tokens, self.MARK))
                b = (b * 1000003 + val) % self.n_buckets
            return b
        if self.key_mode == 'rare':
            idx = torch.arange(T, dtype=torch.long, device=tokens.device)
            last = torch.where(tokens == self.EOS, idx, torch.full_like(idx, -1)).cummax(dim=1).values
            since = idx.unsqueeze(0) - last
            ranks = self.freq_rank[tokens]
            best_r = torch.full((B, T), 1 << 30, dtype=torch.long, device=tokens.device)
            best_t = torch.full((B, T), self.EOS, dtype=torch.long, device=tokens.device)
            for j in range(self.W):
                ii = torch.clamp(torch.arange(T, device=tokens.device) - j, min=0)
                r = ranks[:, ii]
                t = tokens[:, ii]
                valid = (j <= since) & (r < best_r)
                best_r = torch.where(valid, r, best_r)
                best_t = torch.where(valid, t, best_t)
            return (best_t * 2654435761) % self.n_buckets
        idx = torch.arange(T, dtype=torch.long, device=tokens.device)
        eos = self.EOS
        last = torch.where(tokens == eos, idx, torch.full_like(idx, -1)).cummax(dim=1).values
        since = idx.unsqueeze(0) - last          # (B,T) 距最近 EOS 的位置数
        b = torch.zeros(B, T, dtype=torch.long, device=tokens.device)
        for j in range(self.K):
            if j == 0:
                shifted = tokens
            elif j < T:
                shifted = F.pad(tokens[:, :T - j], (j, 0), value=eos)
            else:
                shifted = torch.full_like(tokens, eos)
            val = torch.where(j <= since, shifted, torch.full_like(shifted, eos))
            b = (b * 1000003 + val) % self.n_buckets
        return b

    def forward(self, h, tokens, ablate=False):
        b = self.buckets(tokens)                       # (B,T)
        idx = b.reshape(-1)
        v = self.values[idx].reshape(*h.shape[:-1], self.values.shape[1])  # (B,T,d_v)
        if self.row_gate is not None:
            g = torch.sigmoid(self.row_gate[idx]).reshape(*h.shape[:-1], 1)
        else:
            g = torch.sigmoid(self.gate(h))
        out = v if self.direct else self.output(v)
        if self.scale_mode == "residual":
            out = F.layer_norm(out, out.shape[-1:])
            out = out * h.pow(2).mean(dim=-1, keepdim=True).sqrt() * self.gain
        out = g * out
        if ablate:
            out = out * 0
        self.last_buckets = b.detach()
        self.last_gate_mean = g.detach().mean().item()
        return h + out
