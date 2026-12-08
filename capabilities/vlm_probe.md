---
id: vlm_probe
title: VLM 端点自检：读 /v1/models 的 root 字段并发一张探针图，确
kind: parse
impl: kpforge.parse.tools:_vlm_probe
params:
  type: object
  properties: {}
returns: reachable, served_id, actual_root, vision.ok
cost: gpu
max_tokens_per_call: 500
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- parse
- vlm
- gate
note: ''
---

VLM 端点自检：读 /v1/models 的 root 字段并发一张探针图，确认真的是多模态端点（防止端口标签错位）。