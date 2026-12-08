---
id: chunk_score
title: 算 ChunkScore = w_bq*BQ + w_ss*SS + w_sd*
kind: chunk
impl: kpforge.chunk.tools:_chunk_score
params:
  type: object
  properties:
    partitions:
      type: array
      items:
        type: object
    document:
      type: object
    token_limit:
      type: integer
      default: 2000
    n_tokens:
      type: integer
      default: 150
      description: 边界后取多长窗口算增量似然
    tau_li:
      type: number
      default: 0.5
    w_bq:
      type: number
      default: 1.0
      description: 切点干净度权重（单位 nats/边界）
    w_ss:
      type: number
      default: 1.0
      description: 块内连贯度权重（单位 nats/边界）
    w_sd:
      type: number
      default: 1.0
      description: SD 权重（SD 已乘以 mean|Δ| 换算成 nats）
    use_llm:
      type: boolean
      default: true
      description: False 则不算 LI（只出 SD/Pen，零成本）
    use_embedder:
      type: boolean
      default: false
      description: False 则不接嵌入，SD_div 标为不可用
    seam_table_note:
      type: boolean
      default: true
      description: 已固定行为：每次调用先算一张全文档接缝表，各候选查表（本参数无效果，仅为契约占位）
  required:
  - partitions
  - document
returns: components[], rows[], bias, identity_check
cost: expensive_llm
max_tokens_per_call: 200000
side_effect: pure
deterministic: false
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- chunk
- score
note: ''
---

算 ChunkScore = w_bq*BQ + w_ss*SS + w_sd*SD_in_nats（τ-free、幅度版、加性），并把**每一个分量**落盘，使参数可离线重放标定。LI 走输入 token logprob；SD_div 未接真嵌入时明确标 unavailable。


## 口径：`k_span`（2026-06 加）

每个分量、每条横表行都带 `k_span = [k-1, k+1]`。含义只有一句：**这个分数只能在
这个 K 范围内与其他候选比较。**

原因是实测的：`chunkscore` 是**逐边界加性求和**（`BQ = mean(−Δ) over cuts`、
`SS = mean(Δ) over internal seams`），不同 K 的分区项数不同，不在同一量纲。

* 同一份原文上，K=2 的纯文本行拿 1.0890，低是因为**只有一条边界**，不是因为切得差
  —— 它那条唯一边界的 LI 反而满分。
* 更刺眼的是方向：`m3_mixed.md`（把 `三、`/`四、` 的 `##` 删掉，三节糊成一块
  2380 token）拿 **1.5761**，**高于原稿（K=6）的 1.4532**。吞掉真实的节，让
  `BQ`（少了两条 Δ 为正的"脏切点"）和 `SS`（这两个边界 Δ 高，按定义"该粘"）
  双双加分。

`BQ/SS` 互为对偶、本意就是做 K 中性，但它依赖 Δ 把真缝判准；实测 Δ 在 6 条真节缝上
的平均排名是 9.2/32，而 m3 吞掉的两条恰被 Δ 判成"连续"（17/32、16/32）。

因此：**跨 K 的语义比较只有一个工具 —— 下游 `chunk_downstream_quality`（probe）**。
`select_partition` 的排序梯子按 `k_span` 分组：组间只认 probe，组内才用 ChunkScore。
如果将来要做跨 K 的通用语义分，前提是有一个**准的缝参照**，而现有两个内在测量都不
够格：Δ 4/6（平均排名 9.2/32）、嵌入落差 1−cos **2/6 ≈ 随机**（16.0/32，随机期望 16.5）。

## SD 的两个口径，以及 **2026-06 起命令行默认接真嵌入**

`SD` 是「块间区分度」，有两条路：

| 口径 | 来源 | `sd_source` | 实测 |
|---|---|---|---|
| `SD_div` | 真嵌入（Qwen3-Embedding-0.6B / 1024 维，`/v1/embeddings`），`SD = 1 - mean-cos` | `div` | golden doc：c1/c2 `0.4221`、c3 `0.3812` |
| `SD_dup` | 纯字符串：块间 token 3-gram Jaccard 重复占比，`SD = 1 - dup` | `dup` | 全语料 `dup = 0` → `SD = 1.0`（**常数**） |

关键事实：**`SD = 1.0` 是常数，只平移分数、不参与定序**。以前命令行默认不带
`--embedder`，于是所有冻结分数里的 SD 项都是这个常数 —— 报告里出现的排序完全由
`BQ + SS` 决定，SD 从未区分过候选。现在：

* 命令行 `score-frozen` **默认接真嵌入**（`--no-embedder` 可关）；
* 嵌入服务不可用时自动落回 `SD_dup`，并在 `providers.sd_div` 里写明原因，
  **不把替身洗成模型**（`hash_ngram_embedder` 的标签里带 `STAND-IN, not a real
  embedding model`，它算出的余弦可以为负，`SD = 1 - mean_cos` 会越界 —— 越界本身就是
  "这不是真嵌入"的信号）；
* 工具层 `use_embedder` 默认仍是 `false`：离线单测不该依赖网络，接不接由调用方显式决定。

## 与设计文档的三处差异（2026-06，逐条有实测）

设计 §4.2 给的是：

```
ChunkScore = (w_li * LI + w_sd * SD) * (1 - Pen)      LI = 边界通过率，SD = SD_dup / SD_div (0~1 比率)
```

实现给的是加性三幅度项：

```
ChunkScore = w_bq * BQ + w_ss * SS + w_sd * SD_in_nats
```

| # | 设计 | 实现 | 为什么改（实测） |
|---|---|---|---|
| 1 | `LI` = 边界**通过率**（K 无关的比率） | `BQ = mean(-Δ)` 幅度平均，另加 `SS = mean(Δ)` | 只用 BQ 时分数随块数单调下降 —— 正是设计要消的尺寸代理；`BQ` 与 `SS` 互为对偶（一个偏好粗块、一个偏好碎块），相加才有内点最优。`SS` 是**设计文档里没有的量** |
| 2 | `SD` 是 `[0,1]` 比率，与 `LI` 加权相加 | `SD = 1 - ρ̂` 再乘**文档级** `mean|Δ|` 换成 nats | 两个比率和一个 nats 量纲混加没有单位意义；换成 nats 后三项同量纲、可直接相加。换汇率必须是文档级常数：取候选自己的 `mean|Δ|` 会让排序第一名由换汇率决定（实测 0.578~0.615 浮动足以换掉第一名） |
| 3 | `Pen` 乘性打折 `(1 - Pen)` | `Pen` **不进分数**，只作诊断落盘 | 上游切分已保证非原子块不超 `T_max`，实测 `Pen` 恒为 0；而乘性项是合取语义 —— 旧版实测把 `4/5` 个候选的分数精确打成 `0`，整张表失去意义 |

**仍与设计一致的部分**：`Δ` 的定义与 `N=150`、`τ_li`/`τ_Δ` 两级归一化、`LI` 通过率照常落盘（降为报告口径）、
`SD_dup`/`SD_div` 双口径、`corr(ChunkScore, K)` 的块数偏置校验、`k_span` 标注。

### `SS` 的定义：内部边界

`SS = mean(Δ)`，其中「内部边界」= **这个候选没用上、且严格落在某个块内部的单元边界**：

1. 单元边界取 `structural_units(doc)` 里每个 block 的 `start`（**内容坐标**，标题已跳过 `# `）；
2. 排除 `cut_pos ∈ 该候选切点` 的那些（**deco 坐标**，切点就下在 `cut_pos` 上）；
3. 只保留满足 `chunk.start < pos < chunk.end` 的（严格在块内，块首尾不算）。

**2026-06 修过一个坐标 bug**：第 2 步原先写成 `pos in cuts_set`，`pos` 是内容坐标、
`cuts_set` 是 `chunk.start`（deco）—— 差一个前缀宽（标题 3 字符，61 vs 64），集合永不相交，
排除一次都没生效。后果是同一篇文档所有候选的 `SS` 完全相同（实测三候选都是 `0.512501`），
`SS` 号称的"与 BQ 对偶"完全落空，分数差异只来自 `BQ` 与 `SD`。修复后（`SS` 0.5868 / 0.5413）
排序不变，但 `SS` 才开始真的随候选变化。回归测试见
`tests/test_score.py::test_internal_seams_exclude_cuts_in_the_same_coordinate_system`。

**没有「接缝」这个设计术语**：设计只说**边界**（一个候选的 `K-1` 个切分处）。`seam_table` 是实现层的
文档级缓存（单元起点 ∪ 全部候选切点，各算一次 `Δ` 后候选查表），作用是让成本与候选数无关、并保证
候选间的 `Δ` 同源可比；它不是打分对象，`SS` 用的"内部边界"也只是它里面的一个子集。