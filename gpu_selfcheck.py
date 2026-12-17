"""大显存改造的自检与对拍。

在目标机上跑一次，三件事：

1. 环境报告：torch / CUDA / 每张卡的显存与计算能力。
2. 显存预算：给定表行数与维度，算出「训练可容纳行数」与「纯推理可容纳行数」。
3. 数值对拍：同一 seed、同一输入，分别走「值表在 CPU」与「值表在 GPU」两条路径，
   比较梯度与更新后的值表。差异超阈值即视为改造破坏了语义。

用法：
    python gpu_selfcheck.py                    # 全部检查
    python gpu_selfcheck.py --skip-bench       # 只跑环境 + 对拍
    python gpu_selfcheck.py --bench-micro-batch 8 --bench-seq-len 1024
"""
import argparse
import json
import math
import time

import torch

from scale_model import ScaleConfig, ScaleLanguageModel, SparseAdamW


def env_report():
    print("=" * 70)
    print("环境")
    print("=" * 70)
    info = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    print(json.dumps(info, indent=2))
    devices = []
    for i in range(info["device_count"]):
        p = torch.cuda.get_device_properties(i)
        devices.append({
            "index": i,
            "name": p.name,
            "total_gib": round(p.total_memory / 1024 ** 3, 2),
            "cc": f"{p.major}.{p.minor}",
            "sm_count": p.multi_processor_count,
        })
        print(f"  cuda:{i}  {p.name}  {p.total_memory / 1024 ** 3:.1f} GiB  cc{p.major}.{p.minor}")
    return info, devices


def budget_table(devices, value_dim=512, usable_fraction=0.80,
                 heads=4, top_k=8, effective_tokens=128_000):
    """按行宽算显存能容纳多少值表行。

    训练期每行开销 = 值表 + AdamW 两份状态：fp32 下每行 value_dim 维 × (4 + 4 + 4) B，
    value_dim=512 时 = 512 × 12 = 6144 B/行。
    另单列 last_selected 梯度缓存：每 token 缓存 heads × top_k × value_dim 个元素，跨
    grad_accum 同时驻留；512 维、heads=4、top_k=8、128k token/步时 fp32 ≈ 7.8 GiB、
    bf16 ≈ 3.9 GiB。它不在上面的每行开销里，容量账必须单独扣。
    """
    print()
    print("=" * 70)
    print(f"显存预算（行宽 {value_dim}，可用比例 {usable_fraction:.0%}）")
    print("=" * 70)
    per_row_train_fp32 = value_dim * 4 * 3          # values + exp_avg + exp_avg_sq
    per_row_infer = {
        "fp32": value_dim * 4,
        "fp16/bf16": value_dim * 2,
        "ternary(~2bit)": math.ceil(value_dim * 2 / 8),
    }
    grad_elems = heads * top_k * value_dim * effective_tokens
    grad_resident = {"fp32": grad_elems * 4, "bf16": grad_elems * 2}
    print(f"\n  last_selected 梯度缓存（heads={heads} × top_k={top_k} × d_v={value_dim} × "
          f"{effective_tokens:,} token/步）：")
    print(f"    fp32 {grad_resident['fp32'] / 1024 ** 3:.2f} GiB  |  "
          f"bf16 {grad_resident['bf16'] / 1024 ** 3:.2f} GiB（跨 grad_accum 驻留）")
    rows = []
    for d in devices:
        avail = d["total_gib"] * (1024 ** 3) * usable_fraction
        row = {"gpu": d["index"], "name": d["name"], "avail_gib": round(avail / 1024 ** 3, 1)}
        row["train_rows_fp32"] = int(avail / per_row_train_fp32)
        row["value_grad_resident_fp32_gib"] = round(grad_resident["fp32"] / 1024 ** 3, 2)
        row["value_grad_resident_bf16_gib"] = round(grad_resident["bf16"] / 1024 ** 3, 2)
        row["train_rows_fp32_net"] = int(max(0.0, avail - grad_resident["fp32"]) / per_row_train_fp32)
        for k, v in per_row_infer.items():
            row[f"infer_rows_{k}"] = int(avail / v)
        rows.append(row)
        print(f"\n  cuda:{d['index']}  可用 {row['avail_gib']} GiB")
        print(f"    训练(fp32 表 + fp32 AdamW)：{row['train_rows_fp32']:>12,} 行")
        print(f"    扣除 fp32 值表梯度缓存后：{row['train_rows_fp32_net']:>12,} 行")
        for k in per_row_infer:
            print(f"    纯推理({k:<14})：{row[f'infer_rows_{k}']:>12,} 行")
    print(f"\n  参照：作者探针 #10 用 888,854 行；#3 最大档 N=4,000,000 行")
    return rows


def build_pair(seed=1234, n_values=4096, device="cuda"):
    """同 seed 构造两个模型，唯一差别是值表驻留设备。"""
    def make(values_device):
        torch.manual_seed(seed)
        cfg = ScaleConfig(vocab_size=101, d_model=64, layers=2, heads=4, ff_mult=4,
                          max_seq_len=16, n_values=n_values, pkm_layer=1, pkm_heads=2,
                          top_k=4, d_query=8, pkm_dv=64, pkm_values_device=values_device)
        return ScaleLanguageModel(cfg).to_device(torch.device(device))
    return make("cpu"), make("cuda")


def parity_check(device="cuda", n_values=4096, steps=3, seed=1234, tol=1e-4):
    print()
    print("=" * 70)
    print("数值对拍：值表在 CPU vs 值表在 GPU")
    print("=" * 70)
    if not torch.cuda.is_available():
        print("  无 CUDA，跳过对拍")
        return None

    model_cpu, model_gpu = build_pair(seed=seed, n_values=n_values, device=device)
    assert model_cpu.pkm.values.device.type == "cpu", "CPU 路径值表未在 CPU"
    assert model_gpu.pkm.values.device.type == "cuda", "GPU 路径值表未在 GPU"
    # 值表用 "cuda" 无卡号时须跟随模型实际卡，否则多卡机上索引会跨卡
    assert model_gpu.pkm.values.device == model_gpu.blocks[0].qkv.weight.device,         f"值表设备 {model_gpu.pkm.values.device} 未跟随模型设备 {model_gpu.blocks[0].qkv.weight.device}"

    # 其他参数必须逐位一致，否则对拍无意义
    sd_cpu, sd_gpu = model_cpu.state_dict(), model_gpu.state_dict()
    for k in sd_cpu:
        if k == "pkm.values":
            continue
        a, b = sd_cpu[k], sd_gpu[k]
        if a.shape != b.shape or not torch.allclose(a.float(), b.float(), atol=0, rtol=0):
            raise AssertionError(f"参数不一致（对拍前提被破坏）: {k}")

    torch.manual_seed(999)
    tokens = torch.randint(0, 101, (2, 16), device=device)
    opt_cpu = SparseAdamW(model_cpu.pkm.values, lr=1e-2)
    opt_gpu = SparseAdamW(model_gpu.pkm.values, lr=1e-2)

    grad_diff = 0.0
    for _ in range(steps):
        for model, opt in ((model_cpu, opt_cpu), (model_gpu, opt_gpu)):
            model.zero_grad(set_to_none=True)
            _, loss = model(tokens, tokens)
            loss.backward()
            grads = model.pkm.last_selected.grad.detach().float()
            if model is model_cpu:
                grad_cpu = grads.cpu().clone()
            else:
                grad_diff = max(grad_diff, (grads.cpu() - grad_cpu).abs().max().item())
            model.collect_value_gradients()
            model.apply_value_gradients(opt)

    v_cpu = model_cpu.pkm.values.detach().float().cpu()
    v_gpu = model_gpu.pkm.values.detach().float().cpu()
    diff = (v_cpu - v_gpu).abs()
    scale = v_cpu.abs().mean().item()
    rel = diff.max().item() / (scale + 1e-12)

    print(f"  命中行梯度最大绝对差 : {grad_diff:.3e}")
    print(f"  值表更新最大绝对差   : {diff.max().item():.3e}")
    print(f"  值表尺度(均值|v|)    : {scale:.3e}")
    print(f"  相对差               : {rel:.3e}  (阈值 {tol:.0e})")

    ok = grad_diff < 1e-3 and rel < tol
    print(f"  裁决                 : {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("  排查：先看 collect_value_gradients 里的 .to(dev) 是否把梯度投到了值表设备，")
        print("        再看 SparseAdamW.step 的 summed dtype 是否与 gradients 一致。")
    return {"grad_max_abs_diff": grad_diff, "values_max_abs_diff": diff.max().item(),
            "values_relative_diff": rel, "pass": ok}


def bench(device="cuda", micro_batch=8, seq_len=1024, grad_accum=2, n_values=1_000_000,
          d_model=1024, layers=36, steps=5, pkm_dv=512):
    print()
    print("=" * 70)
    print(f"训练吞吐基准（micro_batch={micro_batch} seq={seq_len} accum={grad_accum} "
          f"N={n_values:,} d={d_model} L={layers}）")
    print("=" * 70)
    if not torch.cuda.is_available():
        print("  无 CUDA，跳过")
        return None
    torch.manual_seed(0)
    cfg = ScaleConfig(d_model=d_model, layers=layers, heads=16, max_seq_len=seq_len,
                      n_values=n_values, pkm_layer=layers // 2, pkm_dv=pkm_dv,
                      pkm_values_device="cuda")
    model = ScaleLanguageModel(cfg).to_device(torch.device(device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p is not model.pkm.values], lr=3e-4)
    vopt = SparseAdamW(model.pkm.values, lr=1e-3)

    tokens = torch.randint(0, 50257, (micro_batch, seq_len + 1), device=device)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = tokens[:, :-1], tokens[:, 1:]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / grad_accum).backward()
            model.collect_value_gradients()
        model.apply_value_gradients(vopt)
        opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    tokens_per_step = micro_batch * seq_len * grad_accum
    tps = tokens_per_step * steps / dt
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"  {steps} 步耗时      : {dt:.2f}s")
    print(f"  吞吐             : {tps:.0f} token/s")
    print(f"  峰值显存         : {peak:.1f} GiB")
    print(f"  参照作者(N=4M,3080): 2,636 token/s / 10.78 GiB")
    return {"tokens_per_sec": tps, "peak_gib": peak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-values", type=int, default=4096)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--bench-micro-batch", type=int, default=8)
    ap.add_argument("--bench-seq-len", type=int, default=1024)
    ap.add_argument("--bench-grad-accum", type=int, default=2)
    ap.add_argument("--bench-n-values", type=int, default=1_000_000)
    ap.add_argument("--bench-steps", type=int, default=5)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    _, devices = env_report()
    rows = budget_table(devices)
    parity = parity_check(device=args.device, n_values=args.n_values)
    perf = None
    if not args.skip_bench:
        perf = bench(device=args.device, micro_batch=args.bench_micro_batch,
                     seq_len=args.bench_seq_len, grad_accum=args.bench_grad_accum,
                     n_values=args.bench_n_values, steps=args.bench_steps)

    print()
    print("=" * 70)
    if parity is None:
        verdict = "SKIP"
        print("未检测到 CUDA，已跳过 CPU/GPU 数值对拍：本机没有验证任何数值")
    else:
        verdict = "PASS" if parity["pass"] else "FAIL"
    print(f"总结论：{verdict}")
    print("=" * 70)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"devices": devices, "budget": rows, "parity": parity,
                       "perf": perf, "verdict": verdict}, f, indent=2)
        print(f"已写入 {args.report}")
    return {"PASS": 0, "FAIL": 1, "SKIP": 2}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
