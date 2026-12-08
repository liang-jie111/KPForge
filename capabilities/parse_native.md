---
id: parse_native
title: L0/L1 原生文本层解析：docx/pdf/doc/md/txt/html 直
kind: parse
impl: kpforge.parse.tools:_parse_native
params:
  type: object
  properties:
    path:
      type: string
  required:
  - path
returns: document（四件套：content_md / span_map / sidecar / parse_meta）
cost: free
max_tokens_per_call: 0
side_effect: pure
deterministic: true
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- parse
- native
note: ''
---

L0/L1 原生文本层解析：docx/pdf/doc/md/txt/html 直接抽取正文与结构，不调用任何模型。`.doc`（OLE2/Word97）由 piece table 提正文，表格结构从单元格标记反推（fidelity=inferred）。