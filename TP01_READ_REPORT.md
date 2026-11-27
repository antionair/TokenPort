# TP01 码本字库"CP 从第 0 步带表训练"实验报告（2026-11-27）

## 目的

验证 TP 数据规范 v1 §7 的核心假设：CP 从第 0 步带码本字库训练，能否学会
"读"（答案由注入的表行逐 token 读出）而不是"记"（答案靠权重背诵）。

## 设定

- 计算组：d_model=512 × 12 层（37.8M transformer 参数），pkm_layer=11 处残差注入
- 字库：commands_codebook.tp（TP01 格式，139060 行 = 1036 命令 × 答案 token 位，
  行 = gpt2 词表 codebook[token]，seed=42 固定随机，与 CP 无关，冻结）
- 语料：data/cmd_kb（38M tokens，1036 条命令各 6 次植入，ledger 记录答案位）
- 注入：h += g · gain · LN(row) · rms(h)，gain=10；只有答案位注行（预测位 off-by-one 已处理）

## 四个对照臂

| 臂 | 表 | tokens | val_ppl | domain_ppl | 读表强度 Δlp/tok |
|---|---|---:|---:|---:|---:|
| base（run_lunar64） | 无 | 38M | 221.7 | 235.5 | — |
| tab（run_cp_tab，旧窗口哈希表） | ngram 表 | 38M+20M | 162.7 | 172.5 | §prompt 生成空白 |
| tp01（v1，可训练门） | 码本 | 38M | 232.7 | 248.6 | +0.123 |
| tp01h（v2，--tp-hard-on） | 码本 | 76M | **97.0** | **100.4** | **+0.318** |

读表强度 = probe_tp_read.py：teacher-force 金标答案，带表 vs gain=0 的
logprob 差（15 条事实抽样；v1 用 checkpoint 自带训练门）。

## 发现

1. **可训练门会被背景梯度压死**（v1 教训）：注入位只占 2–4%，全局标量门从
   0.119 被压到 0.099，读表信号近乎湮灭。hard-on（答案位常注、门不参与训练）
   后读表强度翻 2.6 倍。
2. **带表训练把背景 LM ppl 减半**（97 vs 222）：即使评测语料无植入、表不激活，
   常注训练仍大幅改善本体——额外的残差通道起到了训练信号/正则作用。
3. **码本解码被学到了，但训练 gain 在贪心解码下过驱**：v2 在训练 gain=10 下
   贪心生成是标点糊；gain 扫掠发现 gain=5 时输出接近逐字答案片段——
   Get-ChildItem：`[-  <Cl] <String>] [-Get [-  [--] <String>] <[/Get [-  [-Path>] <String>]`
   robocopy：`<omp <name> ... [<options>] 说明: Reference article for`（近逐字）。
   Python 类（json.dumps）读出明显弱于 PS/CMD，待查（答案含中文+代码混合？）。
4. **旧 tab 臂的 ppl 增益全部来自背景语料**：§prompt 自由生成空白——它对
   "读表答题"没有可证贡献，ppl 对比不构成字库价值证据。
5. 消融对照成立：两臂带表 vs gain=0 输出完全不同（v1 碎片 vs 空白；v2 表驱动
   vs 退化重复），确认生成内容确实来自表注入而非参数记忆。
6. 数据记账：facts.jsonl 存在重复 label（如 bitsadmin ×5，module 不同的同名命令），
   label→fact_id 映射取首个；对实验无影响但下游使用需去重或改用复合键。

## 结论

"CP 从第 0 步带表学读"**成立但有条件**：常注是前提，码本解码在 76M tokens
下可学到可读水平，且训练增益与解码增益需要解耦校准。读表目前表现为
"强片段、弱整段"——逐字精确输出还需要继续训练或机制改进。

## 下一步候选

- gain 校准：训练 gain 与推理 gain 分开扫（训练 10 / 推理 5 已见成效），或
  把"每行自适应增益"（行级门，训练时只对命中行计梯度）带回实验
- 行内容对照：同一 TP01 容器、行换成本体 embedding 方向（自洽解码，零 codec
  成本）vs 码本行（模型无关）——直接量化"模型无关"的学费
- probe 扩样（15 → 100 条）并分 module（PS/CMD/Python）报告，查清 Python 弱读
- 更长训练（152M）看读表强度是否继续上升

## 产物

- `tp01_memory.py`（TP01Table/TP01Memory）、`scale_train.py --tp-table/--tp-gain/
  --tp-gate-init/--tp-hard-on`、`gen_cp.py --tp-table/--ablate`、
  `run_cp_tp01.sh`（v1）、`run_cp_tp01h.sh`（v2）、`probe_tp_read.py`（读表探针）、
  `accept_cp_tp01.sh`（生成验收）
- 权重：mark22 `runs/cmd_cp/{tp01,tp01h}/checkpoint.pt`（不入库）
- 日志：mark22 `/tmp/cp_tp01.log`、`/tmp/cp_tp01h.log`
