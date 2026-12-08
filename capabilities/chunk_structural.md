---
id: chunk_structural
title: c1_structural 候选：零 LLM 纯物理结构切分
kind: chunk
impl: kpforge.chunk.tools:_chunk_structural
params:
  type: object
  properties:
    token_limit:
      type: integer
      default: 2000
    section_first:
      type: boolean
      default: true
    pseudo_headings:
      type: boolean
      default: true
      description: 编号伪标题（`2、执行/判断标准`）当可切边界
    document:
      type: object
      description: 四件套；省略则用 ctx.state 里已解析的文档
returns: partition（candidate/representation/k/boundaries/chunks）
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
- candidate
- c1
note: ''
---

c1_structural 候选：零 LLM 纯物理结构切分。按单元表贪心累积到 token 上限，边界不落在单元内部（仅单元自身超长时才拆并标记）。

## 编号伪标题（`pseudo_headings`，默认开）

业务文档常把一节写成 `1、流程图` + 图、`2、执行/判断标准` + 表：这些编号行是**子标题**，
不是列表项，业务金标就在它们前面下刀。判据四条同时成立（`numbered_pseudo_headings`）：

1. 作用域是**节**（`section_heading_units`）； 
2. 节内以编号开头的**单元** ≥ 2 个（段落单元；VLM 转录里的行内 `1. 标题：…` 不算）；
3. 这些单元**全部** ≤ 24 字（`PSEUDO_LABEL_MAX_CHARS`）；
4. 每个后面紧跟**非编号**单元 —— "标签 + 正文"配对，不是并列项相邻。

守卫：当前块已攒够 60 token（`PSEUDO_MIN_FLUSH_TOKENS`）才在此收口，否则节首那个标签
会单独成块（实测 `1、流程图` 切了会得到「节标题 + 一行标签」的 12 token 块）。

反例（必须不被切开）：`三、注意事项` 的 169/29/145/11 四条 —— 有条长项，整节不触发；
其中第 4 条「特殊产品按要求执行」11 字 + 表格单看也像标签，但整节条件不成立。

阈值 24 是六篇语料的拟合值（真标签 5~20 字、真列表项最小 29 字，空档 9 字），换语料要重看：
阈值 30~40 开始吃 `1、未使用提前结清AI助手的场景 / 2、使用…`，60+ 开始吃
`1、方案审批层级见下表 / 2、复核要求`。

配套门禁口径：G6 的碎块豁免用**最小结构原子**（`labelled_spans_of` = 节再按伪标题切一层），
不用"节"。否则伪标题切出的「判断标准表」607 token 会被判碎块，c1 出局、c2 当选。