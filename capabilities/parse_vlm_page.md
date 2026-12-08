---
id: parse_vlm_page
title: L3：用本地 VLM 把单页图像逐字转录成 Markdown（表格/公式/层级一
kind: parse
impl: kpforge.parse.tools:_parse_vlm_page
params:
  type: object
  properties:
    image_path:
      type: string
      description: 页面图像路径（PNG/JPG）
    pdf_path:
      type: string
      description: 或给 PDF 路径 + page_index
    page_index:
      type: integer
      description: 0 起的页序号，配合 pdf_path
    dpi:
      type: integer
      default: 200
returns: md, page_index, is_generated=false
cost: gpu
max_tokens_per_call: 6000
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 30.0
retries: 0
tags:
- parse
- vlm
note: ''
---

L3：用本地 VLM 把单页图像逐字转录成 Markdown（表格/公式/层级一次到位）。只转录不解释。