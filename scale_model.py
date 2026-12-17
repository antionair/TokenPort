from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from pkm import ProductKeyMemory
from ngram_memory import NGramMemory
from tp01_memory import TP01Memory


@dataclass
class ScaleConfig:
    vocab_size: int = 50257
    d_model: int = 1024
    layers: int = 36
    heads: int = 16
    ff_mult: int = 4
    max_seq_len: int = 1024
    n_values: int = 0
    pkm_layer: int = 18
    pkm_heads: int = 4
    top_k: int = 8
    d_query: int = 64
    pkm_dv: int = 512
    pkm_scale: str = "none"
    addr_mode: str = "pkm"
    ngram_k: int = 4
    ngram_buckets: int = 65536
    ngram_dv: int = 512
    ngram_scale: str = "residual"
    ngram_direct: bool = False
    ngram_row_gate: bool = False
    ngram_init: str = ""
    ngram_freeze: bool = False
    freeze_emb: bool = False
    ngram_gain: float = 1.0
    ngram_key_mode: str = "window"
    ngram_freq: str = ""
    tp_table: str = ""
    tp_gain: float = 10.0
    tp_gate_init: float = -2.0
    tp_hard_on: bool = False
    dropout: float = 0.0
    # 值表驻留设备："cpu" 复现作者的 20GB 卡妥协；"cuda" 让值表随模型进显存。
    pkm_values_device: str = "cpu"


class ScaleBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.d_model // cfg.heads
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.attn_out = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ff_mult * cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.ff_mult * cfg.d_model, cfg.d_model),
        )

    def forward(self, x):
        b, t, d = x.shape
        n = self.norm1(x)
        qkv = self.qkv(n).view(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(b, t, d)
        x = x + self.attn_out(a)
        return x + self.ff(self.norm2(x))


class SparseAdamW:
    def __init__(self, values, lr, betas=(0.9, 0.999), eps=1e-8):
        self.values = values
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.step_count = 0
        self.exp_avg = torch.zeros_like(values)
        self.exp_avg_sq = torch.zeros_like(values)

    @torch.no_grad()
    def step(self, indices, gradients):
        dev = self.values.device
        indices = indices.reshape(-1).to(dev)
        gradients = gradients.reshape(-1, gradients.shape[-1]).float().to(dev)
        unique, inverse = indices.unique(return_inverse=True)
        summed = torch.zeros(len(unique), gradients.shape[1], device=dev, dtype=gradients.dtype)
        summed.index_add_(0, inverse, gradients)
        counts = torch.bincount(inverse, minlength=len(unique)).unsqueeze(1)
        gradients = summed / counts
        self.step_count += 1
        beta1, beta2 = self.betas
        m = self.exp_avg.index_select(0, unique)
        v = self.exp_avg_sq.index_select(0, unique)
        m.mul_(beta1).add_(gradients, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(gradients, gradients, value=1 - beta2)
        m_hat = m / (1 - beta1 ** self.step_count)
        v_hat = v / (1 - beta2 ** self.step_count)
        self.values.index_add_(0, unique, -self.lr * m_hat / (v_hat.sqrt() + self.eps))
        self.exp_avg.index_copy_(0, unique, m)
        self.exp_avg_sq.index_copy_(0, unique, v)


class ScaleLanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.positions = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(ScaleBlock(cfg) for _ in range(cfg.layers))
        if cfg.addr_mode == "ngram":
            self.pkm = NGramMemory(cfg.d_model, n_buckets=cfg.ngram_buckets,
                                   k=cfg.ngram_k, d_v=cfg.ngram_dv,
                                   scale_mode=cfg.ngram_scale, direct=cfg.ngram_direct, row_gate=cfg.ngram_row_gate,
                                   init_path=cfg.ngram_init, freeze=cfg.ngram_freeze, gain=cfg.ngram_gain,
                                   key_mode=cfg.ngram_key_mode, freq_path=cfg.ngram_freq)
        elif cfg.n_values:
            self.pkm = ProductKeyMemory(cfg.d_model, cfg.n_values, cfg.pkm_heads, cfg.top_k,
                                        cfg.d_query, cfg.pkm_dv, sparse_offload=True,
                                        scale_mode=cfg.pkm_scale)
            self.pkm.values.requires_grad_(False)
        else:
            self.pkm = None
        self.tp = TP01Memory(cfg.d_model, cfg.tp_table, gain=cfg.tp_gain,
                             gate_init=cfg.tp_gate_init, hard_on=cfg.tp_hard_on) if cfg.tp_table else None
        self.value_grad_batches = []
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tokens.weight
        if cfg.freeze_emb:
            self.tokens.weight.requires_grad_(False)
        self.apply(self.init_weights)
        self.disable_pkm = False

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def to_device(self, device):
        device = torch.device(device)
        self.tokens.to(device)
        self.positions.to(device)
        self.blocks.to(device)
        self.norm.to(device)
        self.lm_head.to(device)
        if self.pkm is not None and self.cfg.addr_mode == "ngram":
            self.pkm.to(device)
        elif self.pkm is not None:
            self.pkm.query.to(device)
            self.pkm.query_norm.to(device)
            self.pkm.keys1 = nn.Parameter(self.pkm.keys1.to(device))
            self.pkm.keys2 = nn.Parameter(self.pkm.keys2.to(device))
            self.pkm.output.to(device)
            self.pkm.gate.to(device)
            values_device = torch.device(getattr(self.cfg, "pkm_values_device", "cpu"))
            if values_device.type == "cuda" and values_device.index is None and device.type == "cuda":
                # "cuda" 不带卡号时跟随模型实际设备，避免 --device cuda:1 把值表留在 cuda:0
                values_device = device
            self.pkm.values = nn.Parameter(self.pkm.values.to(values_device))
            self.pkm.values.requires_grad_(False)
        if self.tp is not None and self.tp.log_gate is not None:
            self.tp.log_gate.to(device)
        return self

    def collect_value_gradients(self):
        if self.pkm is None or self.pkm.last_selected is None or self.pkm.last_selected.grad is None:
            return
        # 值表在哪个设备，梯度批次就留在哪个设备：值表驻留 GPU 时避免每步 H2D/D2H 往返
        # （默认 CPU 值表时仍有 D2H，但每个 micro-batch 只有一次，不再进 autograd 图）。
        # 不在这里转 fp32——SparseAdamW.step 已做 .float()，早转只会让 grad_accum
        # 个批次的缓存占双份显存。
        dev = self.pkm.values.device
        self.value_grad_batches.append((
            self.pkm.last_selected_indices.reshape(-1).to(dev),
            self.pkm.last_selected.grad.detach().to(dev),
        ))

    def apply_value_gradients(self, optimizer):
        if not self.value_grad_batches:
            return
        indices = torch.cat([item[0] for item in self.value_grad_batches])
        gradients = torch.cat([item[1] for item in self.value_grad_batches])
        optimizer.step(indices, gradients)
        self.value_grad_batches.clear()

    def hidden(self, tokens, tp_rows=None):
        b, t = tokens.shape
        pos = torch.arange(t, device=tokens.device)
        x = self.tokens(tokens) + self.positions(pos)[None]
        for i, block in enumerate(self.blocks, 1):
            x = checkpoint(block, x, use_reentrant=False) if torch.is_grad_enabled() else block(x)
            if self.pkm is not None and i == self.cfg.pkm_layer and not self.disable_pkm:
                x = self.pkm(x, tokens) if self.cfg.addr_mode == "ngram" else self.pkm(x)
            if self.tp is not None and i == self.cfg.pkm_layer and not self.disable_pkm and tp_rows is not None:
                x = self.tp(x, tp_rows)
        return self.norm(x)

    def loss(self, hidden, targets, chunk_size=4096):
        total = torch.zeros((), device=hidden.device)
        count = targets.numel()
        for start in range(0, hidden.shape[0] * hidden.shape[1], chunk_size):
            rows = hidden.reshape(-1, hidden.shape[-1])[start:start + chunk_size]
            labels = targets.reshape(-1)[start:start + chunk_size]
            total = total + F.cross_entropy(self.lm_head(rows), labels, reduction="sum")
        return total / count

    def forward(self, tokens, targets=None, tp_rows=None):
        hidden = self.hidden(tokens, tp_rows)
        return hidden, self.loss(hidden, targets) if targets is not None else None

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens, temperature=0.0):
        self.eval()
        for _ in range(max_new_tokens):
            context = tokens[:, -self.cfg.max_seq_len:]
            logits = self.lm_head(self.hidden(context))[:, -1]
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                next_token = torch.multinomial(logits.softmax(dim=-1) / temperature, 1)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    values = model.pkm.values.numel() if model.pkm is not None else 0
    transformer = sum(p.numel() for p in model.blocks.parameters())
    return {
        "total": total,
        "active": total - values,
        "value_parameters": values,
        "transformer_parameters": transformer,
        "value_bytes_fp32": values * 4,
    }
