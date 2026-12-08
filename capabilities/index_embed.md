---
id: index_embed
title: 知识点向量化：调用本地 embedding 服务（Qwen3-Embedding
kind: index
impl: kpforge.index.tools:_embed
params:
  type: object
  properties:
    texts:
      type: array
      items:
        type: string
    batch_size:
      type: integer
      default: 32
  required:
  - texts
returns: vectors[]
cost: gpu
max_tokens_per_call: 0
side_effect: pure
deterministic: true
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- index
note: ''
---

知识点向量化：调用本地 embedding 服务（Qwen3-Embedding-0.6B, dim=1024）。