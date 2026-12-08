---
id: extract_kp
title: 首轮知识点抽取：固定 prompt，按选中 Schema 从 chunk 抽 0
kind: extract
impl: kpforge.extract.tools:_extract_kp
params:
  type: object
  properties:
    chunk:
      type: object
    schema_types:
      type: array
      items:
        type: string
    doc_view:
      type: object
  required:
  - chunk
returns: kps[]
cost: cheap_llm
max_tokens_per_call: 20000
side_effect: pure
deterministic: false
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- extract
- kp
note: ''
---

首轮知识点抽取：固定 prompt，按选中 Schema 从 chunk 抽 0~N 个知识点，每个知识点必须带 source_span。