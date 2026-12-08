---
id: parse_document
title: 解析编排：自动选路
kind: parse
impl: kpforge.parse.tools:_parse_document
params:
  type: object
  properties:
    path:
      type: string
    max_pages:
      type: integer
      default: 200
      description: L3 逐页转录的页数上限（成本斩杀线）
    allow_vlm:
      type: boolean
      default: true
  required:
  - path
returns: document, route_trace
cost: gpu
max_tokens_per_call: 250000
side_effect: cache_write
deterministic: false
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- parse
- orchestrator
note: ''
---

解析编排：自动选路。docx/doc/md/txt/html->L0；pdf 先试文本层，无可读文本则逐页走 L3 VLM；图片直接走 L3。返回四件套并落站点快照。