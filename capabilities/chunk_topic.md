---
id: chunk_topic
title: c3_topic 候选：句子单元 + 滑窗分批 topic 聚类 + 嵌套块（唯
kind: chunk
impl: kpforge.chunk.tools:_chunk_topic
params:
  type: object
  properties:
    document:
      type: object
    batch_token_limit:
      type: integer
      default: 4000
      description: 滑窗 token 上限（W）；省略用 4000
    token_limit:
      type: integer
      description: T_max；省略则用 config.chunk_token_limit
    k_cap:
      type: integer
      description: K 上界；省略则用 2*ceil(L/T_max)
  required:
  - document
returns: partition, telemetry
cost: cheap_llm
max_tokens_per_call: 60000
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- chunk
- candidate
- c3
note: ''
---

c3_topic 候选：句子单元 + 滑窗分批 topic 聚类 + 嵌套块（唯一无全局先验的候选）。