---
id: extract_reflect
title: 反思补充 Agent（有界）：工具集 lookup_view/read_rang
kind: extract
impl: kpforge.extract.tools:_extract_reflect
params:
  type: object
  properties:
    chunk:
      type: object
    kps:
      type: array
      items:
        type: object
    max_turns:
      type: integer
      default: 3
    max_tool_calls:
      type: integer
      default: 10
  required:
  - chunk
  - kps
returns: kps[], turns, tool_calls, no_progress
cost: expensive_llm
max_tokens_per_call: 120000
side_effect: pure
deterministic: false
idempotent: true
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- extract
- agent
note: ''
---

反思补充 Agent（有界）：工具集 lookup_view/read_range/scan_elements/segment_check/check_schema/find_similar/add_kp|edit_kp|merge_kp/exclude；五条护栏：预算硬杀、no_progress 终止、出口锚定契约、max_kp_growth_ratio、全轨迹落盘。