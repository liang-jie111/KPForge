---
id: chunk_replay_sweep
title: 反事实重放：读已落盘的分量，扫参数（w_li/w_sd/tau_li/tau_s
kind: chunk
impl: kpforge.chunk.tools:_chunk_replay_sweep
params:
  type: object
  properties:
    components:
      type: array
      items:
        type: object
      description: chunk_score 落盘的 components
    variants:
      type: array
      items:
        type: object
  required:
  - components
  - variants
returns: identity_check, variants[], bias_by_variant, usable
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
- score
- replay
note: ''
---

反事实重放：读已落盘的分量，扫参数（w_li/w_sd/tau_li/tau_sim），纯计算、不跑模型。内部先跑 identity_check —— 不通过则任何结论不可用。