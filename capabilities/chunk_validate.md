---
id: chunk_validate
title: AN-2 等价的结构校验：单调、无重叠、无空洞、全覆盖、块长在范围内
kind: chunk
impl: kpforge.chunk.tools:_chunk_validate
params:
  type: object
  properties:
    partition:
      type: object
    document:
      type: object
  required:
  - partition
  - document
returns: problems[]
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
- gate
note: ''
---

AN-2 等价的结构校验：单调、无重叠、无空洞、全覆盖、块长在范围内。