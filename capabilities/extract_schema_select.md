---
id: extract_schema_select
title: Schema Agent：从知识点 Schema Registry 里为本文档选
kind: extract
impl: kpforge.extract.tools:_schema_select
params:
  type: object
  properties:
    document:
      type: object
    doc_view:
      type: object
      description: 全文视图，可选，用于 kp_type_hint
returns: selected_types[]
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
- schema
note: ''
---

Schema Agent：从知识点 Schema Registry 里为本文档选择知识点类型子集（目标有限集，v0 用确定性规则）。