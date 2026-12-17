import argparse
import json
import math
from pathlib import Path
import re
import resource
import time
import unicodedata
import numpy as np
import torch
import torch.nn.functional as F
from scale_model import ScaleConfig, ScaleLanguageModel, SparseAdamW, parameter_counts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--data-dir", default="data/scale")
    p.add_argument("--train-tokens", type=int, required=True)
    p.add_argument("--n-values", type=int, default=0)
    p.add_argument("--pkm-dv", type=int, default=512)
    p.add_argument("--pkm-scale", default="none", choices=["none", "residual"])
    p.add_argument("--addr-mode", default="pkm", choices=["pkm", "ngram"])
    p.add_argument("--ngram-k", type=int, default=4)
    p.add_argument("--ngram-buckets", type=int, default=65536)
    p.add_argument("--ngram-dv", type=int, default=512)
    p.add_argument("--ngram-scale", default="residual", choices=["none", "residual"])
    p.add_argument("--ngram-direct", action="store_true")
    p.add_argument("--ngram-row-gate", action="store_true")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--contrastive-weight", type=float, default=0.0)
    p.add_argument("--ledger", default="")
    p.add_argument("--ngram-init", default="")
    p.add_argument("--ngram-freeze", action="store_true")
    p.add_argument("--freeze-emb", action="store_true")
    p.add_argument("--init-from", default="")
    p.add_argument("--ngram-gain", type=float, default=1.0)
    p.add_argument("--ngram-key-mode", default="window")
    p.add_argument("--ngram-freq", default="")
    p.add_argument("--tp-table", default="", help="TP01 码本字库路径（空=不启用）")
    p.add_argument("--tp-gain", type=float, default=10.0)
    p.add_argument("--tp-gate-init", type=float, default=-2.0)
    p.add_argument("--tp-hard-on", action="store_true", help="答案位常注，门不参与训练")
    p.add_argument("--facts", default="", help="label->fact_id 映射源（facts.jsonl；空=按 data-dir 推导）")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--value-lr-mult", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=1024)
    p.add_argument("--layers", type=int, default=36)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--ff-mult", type=int, default=4)
    p.add_argument("--pkm-heads", type=int, default=4)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--d-query", type=int, default=64)
    p.add_argument("--pkm-layer", type=int, default=18)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--qa-file", default="")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--device", default="cuda")
    p.add_argument("--pkm-values-device", default="cpu",
                   help="值表驻留设备：cpu=复现作者 20GB 卡妥协；cuda=值表全驻显存")
    p.add_argument("--ckpt-skip-values", action="store_true",
                   help="checkpoint 不存值表（值表很大时必开，resume 时值表由初始化重建）")
    return p.parse_args()


def state_dict_for_save(model, skip_values=False):
    """值表可大到几十 GB，存盘耗时且吃内存；需要时跳过（resume 会用初始化重建表）。"""
    sd = model.state_dict()
    if skip_values and model.pkm is not None:
        sd = {k: v for k, v in sd.items() if k != "pkm.values"}
    return {k: v.detach().cpu() for k, v in sd.items()}


def load_tokens(path):
    return np.memmap(path, dtype=np.uint32, mode="r")


class ImplantRows:
    """ledger + facts.jsonl -> 每批 (B,T) 的 TP01 行号（-1=不注入）。

    答案第 i 个 token（全局位置 p+i）由位置 p+i-1 预测，故行号注在 p+i-1。
    """

    def __init__(self, ledger_path, facts_path, table):
        led = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
        label2fid = {}
        for line in Path(facts_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                f = json.loads(line)
                label2fid.setdefault(f["entity"]["label"], f["fact_id"])
        self.starts = np.asarray(led["implant_answer_pos"], dtype=np.int64)
        lens = np.asarray(led["implant_answer_len"], dtype=np.int64)
        self.rids, miss, total, nofid = [], 0, 0, 0
        for name, n in zip(led["implant_owners"], lens):
            fid = label2fid.get(name)
            if fid is None:
                nofid += 1
                self.rids.append(None)
                continue
            r = table.batch_row_ids(fid, np.arange(int(n)))
            self.rids.append(r)
            miss += int((r < 0).sum())
            total += len(r)
        self.order = np.argsort(self.starts)
        self.lens = np.asarray([len(r) if r is not None else 0 for r in self.rids], dtype=np.int64)
        print(f"[tp01] implants={len(self.rids)} rows={total} miss={miss} no_fact_id={nofid}", flush=True)

    def batch(self, cursor, micro_batch, seq_len):
        width = micro_batch * (seq_len + 1)
        lo, hi = cursor, cursor + width
        rows = np.full((micro_batch, seq_len), -1, dtype=np.int64)
        s = self.starts[self.order]
        cand = self.order[(s < hi) & (s + self.lens[self.order] > lo + 1)]
        for j in cand:
            rids = self.rids[j]
            if rids is None:
                continue
            p = int(self.starts[j])
            for i in range(len(rids)):
                src = p + i - 1
                if src < lo or src >= hi:
                    continue
                b, col = divmod(src - lo, seq_len + 1)
                if col < seq_len:
                    rows[b, col] = rids[i]
        return rows


def resolve_facts_path(args):
    if args.facts:
        return Path(args.facts)
    for cand in (Path(args.data_dir) / "facts" / "facts.jsonl",
                 Path(args.data_dir) / ".." / "facts" / "facts.jsonl"):
        if cand.exists():
            return cand
    raise SystemExit("找不到 facts.jsonl（用 --facts 指定）")


def next_batch(data, cursor, micro_batch, seq_len, device):
    width = micro_batch * (seq_len + 1)
    if cursor + width > len(data):
        cursor = 0
    chunk = torch.from_numpy(data[cursor:cursor + width].astype(np.int64)).view(micro_batch, seq_len + 1)
    return chunk[:, :-1].to(device, non_blocking=True), chunk[:, 1:].to(device, non_blocking=True), cursor + width


@torch.no_grad()
def evaluate(model, data, batches, micro_batch, seq_len, device):
    model.eval()
    cursor = 0
    losses = []
    for _ in range(batches):
        x, y, cursor = next_batch(data, cursor, micro_batch, seq_len, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def entropy(flat_indices):
    unique, counts = flat_indices.unique(return_counts=True)
    probabilities = counts.float() / counts.sum()
    return unique.numel(), (-(probabilities * probabilities.log()).sum()).item()


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def token_f1(prediction, reference):
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = {}
    for token in expected:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in predicted:
        if common.get(token, 0) > 0:
            overlap += 1
            common[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction, row):
    references = row.get("accepted_aliases") or [row["answer"]]
    normalized_prediction = normalize_answer(prediction)
    exact = max(float(normalized_prediction == normalize_answer(reference)) for reference in references)
    f1 = max(token_f1(prediction, reference) for reference in references)
    return exact, f1


@torch.no_grad()
def evaluate_qa(model, qa_file, device):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    rows = [json.loads(line) for line in Path(qa_file).read_text(encoding="utf-8").splitlines()]
    exact = []
    f1 = []
    predictions = []
    for row in rows:
        prompt = f"Question: {row['question']}\nAnswer:"
        tokens = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        generated = model.generate(tokens, max_new_tokens=16)[0, tokens.shape[1]:]
        prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()
        answer_exact, answer_f1 = score_answer(prediction, row)
        exact.append(answer_exact)
        f1.append(answer_f1)
        predictions.append({"id": row["id"], "prediction": prediction})
    return {"count": len(rows), "exact_match": sum(exact) / len(exact),
            "token_f1": sum(f1) / len(f1), "predictions": predictions}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "train.jsonl"
    train_path = Path(args.data_dir) / "train_152m.bin"
    eval_path = Path(args.data_dir) / "eval_in_domain_4m.bin"
    domain_path = Path(args.data_dir) / "eval_domain_4m.bin"
    train_data = load_tokens(train_path)
    eval_data = load_tokens(eval_path)
    domain_data = load_tokens(domain_path)
    cfg = ScaleConfig(
        d_model=args.d_model, layers=args.layers, heads=args.heads, ff_mult=args.ff_mult,
        max_seq_len=args.seq_len, n_values=args.n_values, pkm_layer=args.pkm_layer,
        pkm_heads=args.pkm_heads, top_k=args.top_k, d_query=args.d_query, pkm_dv=args.pkm_dv,
        pkm_scale=args.pkm_scale, addr_mode=args.addr_mode,
        ngram_k=args.ngram_k, ngram_buckets=args.ngram_buckets, ngram_dv=args.ngram_dv,
        ngram_scale=args.ngram_scale, ngram_direct=args.ngram_direct,
        ngram_init=args.ngram_init, ngram_freeze=args.ngram_freeze, freeze_emb=args.freeze_emb,
        ngram_gain=args.ngram_gain, ngram_key_mode=args.ngram_key_mode, ngram_freq=args.ngram_freq,
        ngram_row_gate=args.ngram_row_gate,
        tp_table=args.tp_table, tp_gain=args.tp_gain,
        tp_gate_init=args.tp_gate_init, tp_hard_on=args.tp_hard_on,
        pkm_values_device=args.pkm_values_device,
    )
    model = ScaleLanguageModel(cfg).to_device(device)
    implant_rows = None
    if args.tp_table:
        ledger = Path(args.ledger) if args.ledger else Path(args.data_dir) / "ledger.json"
        implant_rows = ImplantRows(ledger, resolve_facts_path(args), model.tp.table)
        print(f"[tp01] table rows={model.tp.table.n_rows} layer(cfg)={args.pkm_layer} gain={args.tp_gain}", flush=True)
    if args.init_from:
        _sd = torch.load(Path(args.init_from) / "checkpoint.pt", map_location="cpu", weights_only=True)
        _cur = model.state_dict()
        _sd = {k: v for k, v in _sd.items() if k in _cur and v.shape == _cur[k].shape}
        _missing, _unexpected = model.load_state_dict(_sd, strict=False)
        print(f"init from {args.init_from}: loaded={len(_sd)} missing={len(_missing)} unexpected={len(_unexpected)}", flush=True)
    counts = parameter_counts(model)
    city_tok = None
    if args.contrastive_weight > 0 and args.ledger:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        _led = json.loads(Path(args.ledger).read_text())
        ids = set()
        for f in _led["facts"]:
            t = _tok(f["city"], add_special_tokens=False)["input_ids"]
            if t:
                ids.add(t[0])
        city_tok = torch.tensor(sorted(ids), device=device, dtype=torch.long)
        print(f"contrastive: {len(city_tok)} city first-tokens", flush=True)
    use_sparse = model.pkm is not None and args.addr_mode == "pkm"
    value_params = [model.pkm.values] if use_sparse else []
    value_ids = {id(p) for p in value_params}
    base_params = [p for p in model.parameters() if id(p) not in value_ids]
    optimizer = torch.optim.AdamW(base_params, lr=args.lr, weight_decay=0.1)
    value_optimizer = SparseAdamW(model.pkm.values, lr=args.lr * args.value_lr_mult) if use_sparse else None
    effective_tokens = args.micro_batch * args.seq_len * args.grad_accum
    steps = args.train_tokens // effective_tokens
    start_step = 0
    values_reinitialized = False
    resume_format_version = None
    resume_path = output / "ckpt_step.pt"
    if args.resume and resume_path.exists():
        sd = torch.load(resume_path, map_location="cpu", weights_only=False)
        resume_format_version = int(sd.get("format_version", 1))
        missing, unexpected = model.load_state_dict(sd["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"checkpoint 包含意外参数: {unexpected}")
        hard_missing = [k for k in missing if k != "pkm.values"]
        if hard_missing:
            raise RuntimeError(f"checkpoint 缺少非值表参数: {hard_missing}")
        if "pkm.values" in missing:
            if not args.ckpt_skip_values:
                raise RuntimeError(
                    "checkpoint 缺少值表 pkm.values，但未开启 --ckpt-skip-values；"
                    "拒绝静默重建值表（确需重建请显式加 --ckpt-skip-values）")
            values_reinitialized = True
            print("[resume][WARNING] checkpoint 未存值表，值表将按当前初始化重建，"
                  "这不是训练过的那张表（--ckpt-skip-values）", flush=True)
        try:
            optimizer.load_state_dict(sd["optimizer"])
        except Exception as e:
            print("optimizer state load failed:", e, flush=True)
        start_step = int(sd["step"])
    elif args.resume:
        print(f"[resume][WARNING] 未找到 {resume_path}，将从 step 0 重新开始", flush=True)
    used = np.zeros(args.n_values, dtype=np.bool_) if args.n_values else None
    cursor = 0
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        def record(row):
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        record({"event": "start", "config": cfg.__dict__, "seed": args.seed,
                "main_lr": args.lr, "value_lr": args.lr * args.value_lr_mult,
                "value_lr_rule": "value_lr = main_lr * value_lr_mult",
                "train_tokens": args.train_tokens, "steps": steps,
                "micro_batch": args.micro_batch, "grad_accum": args.grad_accum,
                "effective_batch_tokens": effective_tokens,
                "values_reinitialized": values_reinitialized,
                "resume_format_version": resume_format_version, **counts})
        for step in range(start_step + 1, steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batch_coverages = []
            batch_entropies = []
            train_loss = 0.0
            for _ in range(args.grad_accum):
                batch_start = cursor
                x, y, cursor = next_batch(train_data, cursor, args.micro_batch, args.seq_len, device)
                tp_rows = None
                if implant_rows is not None:
                    tp_rows = torch.from_numpy(
                        implant_rows.batch(batch_start, args.micro_batch, args.seq_len)).to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden, loss = model(x, y, tp_rows)
                if city_tok is not None:
                    tgt_all = x[:, 1:].reshape(-1)
                    mask = torch.isin(tgt_all, city_tok)
                    if mask.any():
                        hs = hidden[:, :-1].reshape(-1, hidden.shape[-1])[mask]
                        ls = model.lm_head(hs).float()
                        tgt = tgt_all[mask]
                        neg = city_tok[torch.randint(0, len(city_tok), (tgt.numel(),), device=device)]
                        same = neg == tgt
                        if same.any():
                            neg = torch.where(same, (neg + 1) % 50257, neg)
                        ar = torch.arange(tgt.numel(), device=device)
                        margin = ls[ar, tgt] - ls[ar, neg]
                        loss = loss + args.contrastive_weight * (-F.logsigmoid(margin).mean())
                (loss / args.grad_accum).backward()
                if use_sparse:
                    model.collect_value_gradients()
                train_loss += loss.item() / args.grad_accum
                if model.pkm is not None and args.addr_mode == "pkm":
                    flat = model.pkm.last_indices.flatten()
                    unique, value = entropy(flat)
                    used[flat.cpu().numpy()] = True
                    batch_coverages.append(unique / args.n_values)
                    batch_entropies.append(value)
            torch.nn.utils.clip_grad_norm_(base_params, 1.0)
            if value_optimizer is not None:
                model.apply_value_gradients(value_optimizer)
            optimizer.step()
            if step % args.save_every == 0:
                torch.save({"model": state_dict_for_save(model, args.ckpt_skip_values),
                            "optimizer": optimizer.state_dict(), "step": step,
                            "format_version": 2,
                            "ckpt_skip_values": bool(args.ckpt_skip_values)}, resume_path)
            if step == 1 or step % args.log_every == 0 or step == steps:
                metrics = evaluate(model, eval_data, args.eval_batches, args.micro_batch, args.seq_len, device)
                row = {"event": "eval", "step": step, "train_loss": train_loss,
                       "val_loss": metrics, "val_ppl": math.exp(metrics),
                       "elapsed_sec": time.time() - started,
                       "tokens_per_sec": cursor / (time.time() - started)}
                if model.pkm is not None and args.addr_mode == "pkm":
                    row.update({"gate_mean": model.pkm.last_gate_mean,
                                "cumulative_cell_usage": float(used.mean()),
                                "batch_unique_cell_fraction": sum(batch_coverages) / len(batch_coverages),
                                "batch_access_entropy_nats": sum(batch_entropies) / len(batch_entropies)})
                elif model.pkm is not None:
                    row.update({"gate_mean": model.pkm.last_gate_mean})
                if model.tp is not None:
                    row.update({"tp_gate": model.tp.gate_value(),
                                "tp_row_frac": model.tp.last_row_frac})
                record(row)
        val = evaluate(model, eval_data, 32, args.micro_batch, args.seq_len, device)
        domain = evaluate(model, domain_data, 32, args.micro_batch, args.seq_len, device)
        elapsed = time.time() - started
        record({"event": "final", "val_loss": val, "val_ppl": math.exp(val),
                "domain_loss": domain, "domain_ppl": math.exp(domain),
                "elapsed_sec": elapsed, "tokens_per_sec": args.train_tokens / elapsed,
                "peak_gpu_memory_bytes": (torch.cuda.max_memory_allocated(device)
                                          if device.type == "cuda" and torch.cuda.is_available() else 0),
                "cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
        if args.qa_file:
            qa = evaluate_qa(model, args.qa_file, device)
            predictions = qa.pop("predictions")
            record({"event": "fact_qa", **qa})
            (output / "qa_predictions.jsonl").write_text(
                "\n".join(json.dumps(row) for row in predictions) + "\n", encoding="utf-8")
        checkpoint_path = output / "checkpoint.pt"
        torch.save(state_dict_for_save(model, args.ckpt_skip_values), checkpoint_path)
        record({"event": "checkpoint", "path": str(checkpoint_path),
                "bytes": checkpoint_path.stat().st_size,
                "format_version": 2,
                "ckpt_skip_values": bool(args.ckpt_skip_values)})
        (output / "args.json").write_text(json.dumps(args.__dict__, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
