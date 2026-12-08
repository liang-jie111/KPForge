---
id: chunk_model_split
title: c2_model_split 候选：让模型自己在原文中选切点，K 也由模型定（仅
kind: chunk
impl: kpforge.chunk.tools:_chunk_model_split
params:
  type: object
  properties:
    document:
      type: object
    form:
      type: string
      enum:
      - auto
      - full
      - outline_guided
      default: auto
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
max_tokens_per_call: 40000
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 600.0
retries: 0
tags:
- chunk
- candidate
- c2
note: ''
---

c2_model_split 候选：让模型自己在原文中选切点，K 也由模型定（仅用 K_cap=2*ceil(L/T_max) 兜底）。锚点用 head[MASK]tail 定位，五级降级对齐；超长文档自动切到 outline_guided 形态。大纲不外化，只进快照。