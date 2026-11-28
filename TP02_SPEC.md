TP02：可伸缩行格式（700GB 级）
================================

一、为什么改
------------
TP01 是定长 512B 行（512 维 int8）。700GB 只能装 13.7 亿 token 内容。
但绝大部分知识是**文本**，行的本质只是"下一个 token 是哪个"——2 字节就够。

二、分区域（region）
--------------------
  文件头：magic "TP02" | version | n_regions | 每个 region 的描述
  region i: { type(u32), n_rows(u64), row_size(u32), offset(u64) }

  type 0x00  TOKEN   row_size = 2   （u16 token id，最常见）
  type 0x01  VEC8    row_size = 512 （512 维 int8 向量）
  type 0x02  VEC2    row_size = 128 （512 维 2bit 打包）
  type 0x03  VEC16   row_size = 1024（512 维 fp16）

  每个 region 独立哈希空间：
    row_id = fnv1a64(key) % n_rows
    行地址 = offset + row_id * row_size

三、700GB 的容量（只有 TOKEN 区）
---------------------------------
  700 GB / 2 B = 3500 亿行（= 3500 亿 token 内容）
  对比 TP01 512B 行：13.7 亿行 → 提升 250 倍

  推算：1 条事实 ≈ 30 token → 约 116 亿条事实（11.6B facts）

四、冲突与冗余（关键）
----------------------
  直接哈希必冲突。两种办法：
  a) 多表冗余：同一 key 写 M 个 region（M=2，冲突率从 ~15% 降到 ~2%）
  b) 低填充：只填到 30–50%，冲突率线性下降

  700GB 若按 50% 填充 = 175B 有效槽位 → 约 5.8B 事实（每条 30 token × 冗余 2）

五、键的命名空间
----------------
  key = fnv1a64(namespace || entity || attr || pos)
  namespace 1 字节决定 region：
    0x00 → TOKEN 区（文本知识）
    0x01 → VEC8 区（自定义方向）
  —— 一个文件里混两类内容，互不干扰

六、读取
--------
  每 token 读 1 行：2 字节（TOKEN 区）
  700GB SSD 上，2B 随机读仍以 512B 扇区为单位 → 实际读放大 256×
  ⇒ TOKEN 区必须**成块读**：一次读 4KB（2048 行），命中率高时几乎无放大
  或：把 TOKEN 区按 key 分桶聚簇（同一实体的行连续存放），命中一条就读到整段

七、与 CP 的接口
----------------
  CP 侧只需：row_id → token id → 查码本（50k×512 fp16 = 51MB 常驻）
  注入 = codebook[token] × gate × rms(h)
  投影 P（512→d_model）在 CP 内，可训练
