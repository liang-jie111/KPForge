---
id: index_write_es
title: '写 ES：知识点 + provenance（doc_id / chunk_id '
kind: index
impl: kpforge.index.tools:_write_es
params:
  type: object
  properties:
    kps:
      type: array
      items:
        type: object
    index:
      type: string
      default: kp_v1
  required:
  - kps
returns: written, conflicts
cost: free
max_tokens_per_call: 0
side_effect: external_io
deterministic: false
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- index
- es
note: ''
---

写 ES：知识点 + provenance（doc_id / chunk_id / source_span / parser_version / candidate）。幂等写入。