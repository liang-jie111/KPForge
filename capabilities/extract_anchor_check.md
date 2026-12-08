---
id: extract_anchor_check
title: 出口锚定契约：校验每个知识点的 source_span 能否在 content_
kind: extract
impl: kpforge.extract.tools:_anchor_check
params:
  type: object
  properties:
    document:
      type: object
    kps:
      type: array
      items:
        type: object
  required:
  - document
  - kps
returns: accepted, rejected[]
cost: free
max_tokens_per_call: 0
side_effect: pure
deterministic: true
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- extract
- gate
note: ''
---

出口锚定契约：校验每个知识点的 source_span 能否在 content_md 中精确匹配（幻觉拦网）。