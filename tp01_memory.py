"""TP01 码本字库注入（TP 数据规范 v1 / build_tp_codebook.py 的产物）。

行 = codebook[answer_token]（固定随机、与 CP 无关、冻结）；
键 = (fnv1a64(fact_id) * 1000003 + pos) mod 2^64，TP01 文件内 12 字节索引升序。
训练/推理时按 (fact_id, pos) 查出该行，在第 L 层残差注入：
    h += sigmoid(log_gate) * gain * LN(row) * rms(h)
消融：gain=0（外部设置）或 model.disable_pkm=True 时不注入。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MULT = 1000003


def fnv1a64(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def key_of(fact_id: str, pos: int) -> int:
    return ((fnv1a64(fact_id) * MULT) + pos) & 0xFFFFFFFFFFFFFFFF


class TP01Table:
    """TP01 文件读取（与 tp_runtime.py 逐字节一致；行驻内存，索引常驻。"""

    def __init__(self, path):
        import struct
        self.path = path
        with open(path, "rb") as f:
            head = f.read(36)
            magic, ver, n_rows, d_model, dtype, layer, n_index = struct.unpack("<4sIQIIiQ", head)
            assert magic == b"TP01", magic
            assert ver == 1 and dtype == 0, (ver, dtype)
            idx = np.frombuffer(f.read(n_index * 12), dtype=np.dtype([("k", "<u8"), ("r", "<u4")]))
            self.keys = idx["k"]
            self.rids = idx["r"]
        self.n_rows, self.d_model, self.layer = int(n_rows), int(d_model), int(layer)
        self.n_index = int(n_index)
        self.rows = np.memmap(path, dtype="<f2", mode="r",
                              offset=36 + 12 * n_index, shape=(self.n_rows, self.d_model))

    def row_id(self, fact_id: str, pos: int) -> int:
        k = key_of(fact_id, pos)
        i = int(np.searchsorted(self.keys, k))
        if i < self.n_index and self.keys[i] == k:
            return int(self.rids[i])
        return -1

    def batch_row_ids(self, fact_id: str, positions):
        """positions: 1-D int 数组（答案内偏移）-> row_ids（-1=MISS）。"""
        base = (fnv1a64(fact_id) * MULT) & 0xFFFFFFFFFFFFFFFF
        ks = (base + np.asarray(positions, dtype=np.uint64)) & 0xFFFFFFFFFFFFFFFF
        ii = np.searchsorted(self.keys, ks)
        ii = np.clip(ii, 0, self.n_index - 1)
        hit = self.keys[ii] == ks
        out = np.full(len(ks), -1, dtype=np.int64)
        out[hit] = self.rids[ii[hit]].astype(np.int64)
        return out


class TP01Memory(nn.Module):
    """挂接方式与 NGramMemory 相同：在第 L 层输出残差加 delta。

    hard_on=True 时门固定为 1（答案位常注，门不参与训练）——
    用于"CP 从第 0 步学读码本表"的纯净实验，避免背景语料梯度把门压死。
    """

    def __init__(self, d_model, table_path, gain=10.0, gate_init=-2.0, hard_on=False):
        super().__init__()
        self.table = TP01Table(table_path)
        assert self.table.d_model == d_model, (self.table.d_model, d_model)
        self.gain = float(gain)
        self.hard_on = hard_on
        self.log_gate = None if hard_on else nn.Parameter(torch.tensor(float(gate_init)))
        self.rows_t = torch.from_numpy(self.table.rows)          # (N, d) fp16，冻结
        self.last_row_frac = None

    def extra_repr(self):
        return f"rows={self.table.n_rows} d={self.table.d_model} gain={self.gain} hard_on={self.hard_on}"

    def gate_value(self):
        return 1.0 if self.hard_on else float(torch.sigmoid(self.log_gate.detach()).cpu())

    def forward(self, h, row_ids):
        """h: (B,T,d)；row_ids: (B,T) long，-1 = 不注入。"""
        if self.gain == 0.0:
            return h
        sel = row_ids >= 0
        n_sel = int(sel.sum())
        self.last_row_frac = n_sel / row_ids.numel()
        if n_sel == 0:
            return h
        idx = row_ids[sel].cpu()
        rows = self.rows_t[idx].to(h.dtype).to(h.device)          # (M, d)
        v = F.layer_norm(rows, rows.shape[-1:])
        rms = h[sel].pow(2).mean(dim=-1, keepdim=True).sqrt()
        g = 1.0 if self.hard_on else torch.sigmoid(self.log_gate)
        delta = g * self.gain * v * rms
        out = h.clone()
        out[sel] = h[sel] + delta
        return out
