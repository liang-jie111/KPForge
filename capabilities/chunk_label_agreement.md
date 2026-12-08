---
id: chunk_label_agreement
title: 三方序数一致性校验：把 ChunkScore 的排序，与**两个独立标签源**（
kind: chunk
impl: kpforge.chunk.labels:_chunk_label_agreement
params:
  type: object
  properties:
    chunkscore_ranking:
      type: array
      items:
        type: string
      description: ChunkScore 从好到差的候选名
    judge_ranking:
      type: array
      items:
        type: string
        description: 判官导出的排序
    probe_ranking:
      type: array
      items:
        type: string
        description: 下游探针导出的排序
    by:
      type: string
      default: probe
      enum:
      - judge
      - probe
      description: 主判据用哪个标签源。默认 probe：它量的是**可核对的事实**（抽空/重复/主题/span），judge 量的是模型意见，实测
        10 对里有 7 对在 A/B 互换后翻盘
  required:
  - chunkscore_ranking
  - judge_ranking
returns: tau[chunkscore_vs_judge, chunkscore_vs_probe, judge_vs_probe] + verdict
cost: free
max_tokens_per_call: 0
side_effect: pure
deterministic: true
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- chunk
- label
- agreement
note: ''
---

三方序数一致性校验：把 ChunkScore 的排序，与**两个独立标签源**（判官 chunk_preference_judge、下游探针 chunk_downstream_quality）的排序对比，输出 Kendall τ。**不做标定、不设绝对阈值**——只问'三个序数是否一致'。