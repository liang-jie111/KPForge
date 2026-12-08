---
id: chunk_downstream_quality
title: '**标签源（下游口径）**：把每个块真的送去做一次知识抽取，再用可核对的事实衡量'
kind: chunk
impl: kpforge.chunk.probe:_chunk_downstream_quality
params:
  type: object
  properties:
    partitions:
      type: array
      items:
        type: object
      description: '>=1 个 partition（同一文档的切分方案）'
    max_blocks_per_partition:
      type: integer
      default: 20
      description: 每个方案最多探前 N 块（成本封顶）
  required:
  - partitions
returns: per_candidate[{empty_rate,multi_topic_rate,span_miss_rate,empty_char_rate,mixed_char_rate}]
  + ranking + degraded
cost: expensive_llm
max_tokens_per_call: 0
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 900.0
retries: 0
tags:
- chunk
- label
- downstream
- kprobe
note: ''
---

**标签源（下游口径）**：把每个块真的送去做一次知识抽取，再用可核对的事实衡量切分质量：抽空率、块内多主题、源跨度是否落在块内。独立于 chunk_score，也独立于判官；这是「这块能不能抽出干净知识」的证据。


## 口径：它是**唯一**能跨 K 的语义评判（2026-06）

`health` 问的是"这块里的知识抽得出来吗"，与块数无关 —— 这一点在实测里反复被验证：
同一份原文的三次运行分别是 `0.3188 / 0.3188 / 0.6329`，而 `ChunkScore` 在跨 K 时
会给出方向性错误的结论（吞掉真实章节反而加分，见 `capabilities/chunk_score.md`）。

代价是**单次读数不稳**。所以：

* 跨 K 的选择（`select_partition` 的组间定序）必须 `n ≥ 2`：
  `score-frozen <dir> --probe --probe-repeats 2`，排序用**均值**，报告里同时给
  `health_spread`（极差）与 `probe_unstable`（极差 > 0.15 的候选）；
* 同一 K 内的平级比较才可以用 `ChunkScore`（同尺度、同参照，误差部分抵消）；
* `health_by_block_rate`（按块计）保留只作历史对照：它对块大小不敏感，一个 90 字的
  块和 900 字的块在分母里各算 1。

## 为什么**没有**「跨块重复」这一项（2026-06 删除）

它存在过两个版本，两个都不成立：

1. **精确相等版**（归一化去空白 + 小写后比较知识点文本）：在一个 25 行探针的语料上
   **一次都没触发**（所有候选 `= 0`）。知识点文本是模型摘录、不是原文切片，同一句话两次
   抽出几乎不可能一字不差 —— 这个指标从来只是"输出字面有多少重合"的代理。
2. **语义相似版**（嵌入余弦 ≥ `0.92` + 原文区间相邻 ≤ `60` 字才算"被切点劈开"）：
   实现并实测后仍然 `= 0`。故意把切点落在一句话中间，相邻两块也没抽出相似知识点
   （最高余弦 `0.76`，且不在切点附近）—— 半边句子的语义与另外半边本来就不同。

**根本原因**：块是**连续、不重叠**的原文切片（`chunk.text == content_md[start:end]`），
同一句原文不可能落进两个块。所以"两块出现相似知识点"只可能是**原文自己写了两遍**
（制度类文档里表格与正文讲同一条规则非常常见），那是文档的性质，不是切分的错。

因此该指标被整项删除，`health` 只由三项可核对事实构成：
`1 -（抽空率 + 混主题率 + 编造率）`。

**"切点有没有把知识单元劈开"由谁负责**：门禁 `G4`
（`cuts_off_unit_edge`，见 `capabilities/select_partition.md`），它是结构判定、确定性、
不看模型意见。probe 不重复做这件事。
