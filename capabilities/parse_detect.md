---
id: parse_detect
title: 识别文档类型并给出建议解析路线（L0/L2/L3）
kind: parse
impl: kpforge.parse.tools:_parse_detect
params:
  type: object
  properties:
    path:
      type: string
      description: 本地文件路径
  required:
  - path
returns: document_type, suggested_route, reason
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

识别文档类型并给出建议解析路线（L0/L2/L3）。不读全文，只做轻量探测。