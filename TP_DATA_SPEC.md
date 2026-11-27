TP 数据规范 v1
==============
目标：为字库（TP）生产**稳定、可复现、可验证**的事实数据。
稳定性 = 同样的输入永远产出同样的行（键、值、顺序全确定）。

一、事实记录格式（JSONL，一行一条）
----------------------------------
{
  "fact_id":   "Q16:P36",              // 稳定主键 = 实体QID : 属性PID
  "entity":    {"qid": "Q16", "label": "Canada", "lang": "en"},
  "attr":      {"pid": "P36", "name": "capital", "attr_id": 36},
  "value":     {"type": "entity|number|date|string",
                "text": "Ottawa",       // 规范化的值文本（进 TP 的答案）
                "raw": "Q1930",         // 原始值（QID / 数值 / 时间戳）
                "unit": null,           // number 时的单位
                "precision": null},     // date 时的精度
  "answer":    "Ottawa",                // 实际写进表行的答案文本（= value.text）
  "source":    {"dataset": "wikidata", "dump": "20261125",
                "fetched_at": "2026-11-26T19:00:00Z"},
  "rank":      "preferred|normal",      // Wikidata rank
  "state":     "ok|conflict|stale"
}

二、规范化规则（必须执行）
--------------------------
1. 实体：只保留 QID + 英文标签（中文表另一份，lang 字段区分）
2. 数字：去掉千分位，统一小数位；带单位的存 SI 值 + 单位
3. 日期：ISO 8601（YYYY-MM-DD），精度不足时写 YYYY 或 YYYY-MM
4. 实体值：解析成目标实体的英文标签（不存 QID 进答案）
5. 一条 (实体, 属性) 多值时：
   - 优先 rank=preferred
   - 否则取限定符最完整的一条
   - 仍冲突 → state=conflict，不进 TP，记入冲突清单
6. 排序：按 (entity.qid, attr.pid) 字典序，保证导出字节稳定

三、键（写进 TP 的 key）
------------------------
key = (fnv1a64(entity.qid + "|" + attr.pid) * 1000003 + pos) mod 2^64
pos = 答案文本内第几个 token（从 0 开始）
—— 与 CP 规模、表规模无关，永远稳定

四、答案文本模板（进 TP 的行内容）
----------------------------------
  默认：value.text
  长值（>200 token）截断并记 state=truncated
  —— 不做"实体+属性+值"的自然语言化（那是 CP 的措辞工作，不是表的内容）

五、导出与校验
--------------
  产物：
    facts.jsonl          规范化事实（按上述排序）
    facts.manifest.json  条数、sha256、属性白名单、源快照日期
    conflicts.jsonl      冲突条目
  校验：
    - sha256(facts.jsonl) 写进 manifest
    - 重跑一次应得到相同 sha256（确定性）
    - 抽样 1% 人工/规则复核（值类型、单位、日期格式）

六、属性白名单（第一批）
------------------------
  P36  首都        P1082 人口       P2046 面积      P571 成立时间
  P17  国家        P31  类型        P625 坐标      P159 总部
  P276 地点        P37  官方语言     P38  货币      P47  共享边界

七、与 CP 训练的关系
--------------------
  - TP 先构造、后训练 CP（码本版：行 = codebook[token]，与 CP 无关）
  - CP 从第 0 步带表训练，学"读"而不学"记"
  - 训练时按 key 命中率做热行缓存（RAM），冷行走 SSD
