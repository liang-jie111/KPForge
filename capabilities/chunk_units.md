---
id: chunk_units
title: 导出单元表（物理结构单元及其字符区间），供 c2/c3 与调试使用
kind: chunk
impl: kpforge.chunk.tools:_chunk_units
params:
  type: object
  properties:
    document:
      type: object
returns: units[]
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
- inspect
note: ''
---

导出单元表（物理结构单元及其字符区间），供 c2/c3 与调试使用。