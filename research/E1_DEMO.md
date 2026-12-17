# TokenPort E1 配对设计的离线演练

本演练供讨论 [Issue 2](https://github.com/antionair/TokenPort/issues/2) 的实验设计。只需 Python 3.10+ 标准库。以下命令在仓库根目录执行，最后一条需要一个不存在的输出目录。

```sh
python -B -m unittest -v test_e1_design
python -B research/e1_design.py plan --seeds 1 2 3
python -B research/e1_demo.py --output-dir synthetic-e1
```

演示调用真实的 plan 与 analyze，生成 synthetic 标记的计划、18 份人工摘要、配对结果及 paired-displacement.svg。重跑请换目录。演示为 D 臂人为加上 seed/16，主对比应为 0.0625、0.125、0.1875。所有数字和指纹都是夹具。这里没有训练器改动，计划中的参数不能直接当作上游训练命令。

每个种子按 8k 和 128k 监督位置/步分组。A/C 为 CPU 值表，B/D 为 CUDA 值表。B0/D0 对应 B/D，拟沿微批量轴交换两个序列的完整标签，评估保持不变。错配可能保留相关性。预算 4736×8000=296×128000=37888000，序列长 1000、微批量 2，原始游标 37925888。步数和优化器时钟随批量改变。

M 为值表行末初位移范数除以初始范数后的全行均值，零初始范数须在生产端排除并报告。每个独立训练种子的主对比为 (M_D−M_D0)−(M_B−M_B0)。方向比为净位移除以路径长度，仅在多次非零更新行上探索。无有效行时用 null，不把缺失当零。分析器核对已出现种子的六臂和输入指纹的一致性，无法发现整个种子缺席或认证原始数据。请另对照计划确认种子齐全。三种子只作描述，不能推断事实学习或等效。

## 来源与修改

- 上游 antionair/TokenPort 的探针 3、7 提供研究背景。Deepf1sh233 新增配对计划、摘要分析、离线合成演示及测试，使用 AI 辅助。上游未对本设计作出背书。
- 保留上游 LICENSE 及其免责声明，新增材料同样按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 提供。再分享须署名、标注改动、非商业使用并遵守相同方式共享条件。
- 方法背景见 Lample 等 [Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242)、Kingma 与 Ba [Adam](https://arxiv.org/abs/1412.6980)、McCandlish 等 [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)。上述文献不构成本演练结果的实验证据。
