---
id: chunk_doc_view
title: 生成全文视图 doc_view
kind: chunk
impl: kpforge.chunk.tools:_chunk_doc_view
params:
  type: object
  properties:
    document:
      type: object
returns: doc_view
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
- context
note: ''
---

生成全文视图 doc_view **v3**：**章节主题 / 声明式适用范围 / 外部文档依赖**，确定性、零模型调用、一次生成多块共用。不做实体清单、不做现场指代消解。

**v3 的硬契约：每个字段都必须有指名消费者。**没有消费者的字段（v2 的 `terms`、`background`、
节级 `table_shape/table_rows/table_cols`）已删除 —— 留着不是"以后可能有用"，而是邀请误用
（"视图里有实体清单，那我不如全塞进块头"）。

| 字段 | 消费者 | 回答什么问题 |
|---|---|---|
| `sections[].path` / `level` / `subject` | `context.section_owning` / `crumbs_at` / `section_at` | 这块在哪一节、这一节叫什么 |
| `sections[].captions[]` | `context.caption_for` + `resolve._first_line_label` | 节内编号小标题（段落形态） |
| `sections[].span` | `section_ranges` / G3 跨节判定 / G6 整节豁免 | 节边界（deco 口径） |
| `sections[].teams/products/systems` | `resolve._scope_line`（**仅声明节**） | 本节有没有**声明**范围 |
| `references[].title/span` | `context.references_in` + `resolve._inline_annotations` | 哪些内容不在这份文档里 |
| `doc_scope` | **文档级**（知识点挂钩、ES 过滤），不逐块展开 | 整篇对谁生效 |
| `content_sha256` | `freeze` 的 manifest 校验 | 视图与原文是否同一版 |
| `title` / `doc_id` | `crumbs_at` 首级、`resolved` 的 doc 标识 | 文档身份 |


## 两次纠错（都来自用户直接否定）

1. **v1：实体清单**。把全文专名抽成 `entities[]` 塞进每块 —— "抽出来这些孤零零的实体，
   用的时候 chunk 根本不知道该用哪个实体"。已删除。
2. **v2：范围回灌**。本节没声明范围时，把 `doc_scope`（4 个产品 + 5 个系统）抄进块头，
   于是 7 个块里有 6 个带着一字不差的一长串名字 —— "还是孤零零的实体"。
   v3 改成 **范围只认声明，不认提到**：`不可引导APP还款` 里出现 APP ≠ "本节只适用于 APP"。
   只有 `适用团队/适用范围/适用对象` 这类**声明节**，或句中出现 `仅限/仅适用/适用于` 这类
   **限定句式**，才产出 `【适用范围】`。实测块头 `【适用范围】` 出现率 7/7 → 1/7。



块切出来以后，"自己读不懂自己"。实测 `客户协商减免处理流程（一线版）` 的
`2、执行/判断标准（20250528更）` 那一节：小标题是**段落**不是标题，表格 926 token 又超过
（当时口径 T_max=700；现单档 3000，此例的后半段变为同块）两块一分家，表格块开头就是 `| 流程节点 | 执行/判断标准 |` —— 下游抽出来的就是
**一句没有主语的「执行标准」**。

真正缺的信息只有一句：**这条标准是针对哪个流程的标准、对哪些人有效**。所以视图只回答两件事：

| 问题 | 视图字段 | 例 |
|---|---|---|
| 这块讲什么 | `sections[].subject` + `sections[].captions` | `客户协商减免处理流程` + `2、执行/判断标准（20250528更）` |
| 对谁生效 | `sections[].teams / .products / .systems`、`doc_scope` | 团队：热线/在线/投诉专线/3999监管线；产品：滴水贷（4301）… |
| 哪些内容不在本文 | `references` | `《减免办理说明（二线版）》` |

## 被删掉的两样东西（v1 的错误）

1. **`entities[]` 实体清单**。用户原话：「抽取出来这些孤零零的实体，用的时候 chunk 根本不知道
   该用哪个实体」。块拿到 `系统：ICRM系统、outer库、核身验证码、工作台、强核身` 之后并没有变
   聪明 —— 清单越长越像噪音。**删掉**。
2. **现场指代消解**（该合同 / 此方案 / 该节点）。用户原话：「是不是不影响知识完整性啊，是不需要
   解决的」。确实不影响：从"若该合同历史有减免记录，需升级"直接就能推出规则。**不解析**，
   只在 `quality.deictic_ignored` 计数留痕（证明是有意放过，不是没想到）。

## `stats.structure_audit`（2026-06 加）

用**正文**审**节树**，纯规则、0 次模型调用、确定性。存在的理由：`select_partition`
的 G2/G3/`defect_rate` 都是"切分 vs 节树"的一致性判据，**节树自己错的时候它们会
自洽地报完美** —— 实测 `m3_mixed.md`（`三、`/`四、` 的 `##` 被删）三节糊成一块
2380 token，`defect_rate=0.0`、G1–G6 全过。审计换成"正文 vs 节树"的方向，与切分无关。

| 字段 | 含义 | 实测 |
|---|---|---|
| `numbering_lines` / `numbering_in_tree` | 正文里的中文数字章节号 / 节树里有的 | 原稿 6 / 6 |
| `numbering_orphans` | 正文有、树里没有（+ `orphan_examples`） | m3 = 2，v1 = 6 |
| `empty_leaf_sections` | 叶子节只有标题没有正文（+ `empty_leaf_examples`） | m1 = 2 |
| `sections` | 节数 | 原稿 7，m3 5，v1 0 |
| `trusted` / `reasons` | 能否拿节树当评判参照 | m2（`##`→`###`）仍 trusted |

两条口径细节：

* 只认**中文数字 + 顿号**（`一、`）。`1、流程图` 是节内小标题，算进来会让审计凭空
  多出一堆孤儿编号。
* 只有**叶子**节空着才算信号。父节只挂标题、正文全在子节里是正常写法，算成"假标题"
  会误报。

`blocking` 与 `trusted` 要分开读：

* `blocking=[]`（只有 `no_sections`）→ 纯文本/扫描件的**正常输入**，节树不当参照即可，
  选择照常（这就是 c2/c3 的场景）；
* `blocking` 非空（`numbering_orphans` / `empty_leaf_sections`）→ **节树自相矛盾**，
  由节树派生的候选（`c1*`）在 `select_partition` 里被踢出候选池；一个不剩则
  `status=degraded_structure`、`selected=None`，下游 `resolve-selected` 直接停下。

## 三条硬约束

1. **零模型调用**（`stats.generated_by=rules_only`、`model_calls=0`）。视图要一次生成、
   不可变快照、所有候选共用。
2. **宁缺勿滥**。术语只认两种可信形态（行首词条、`X，是指Y`）。实测放宽后抽出
   `('或"当日已生成12378正式件"客户标签', '存在首投')` 这种残渣 —— 一条错的定义会以背景身份
   污染每一块。
3. **边界用 deco（`## ` 的起点）**。切分在 deco 前下刀，块起点常正好等于 deco、比标题内容
   起点小 3 字符；按内容起点划分节，`## 三、减免策略` 开头的块会被判给**上一节**，
   块头摘要行整个错位（实测过；该行现已删除，摘要只作 tags 可选字段）。

## 已知局限

- 只做确定性抽取；语料实测 `terms` 常常为 0（业务文档少有正式定义句），这是**如实**，不是失败；
- 编号类产品靠"3~5 位数字 + 括号"识别，写法不规范的会漏；
- 适用范围按"本节正文里真的提到了"来判，节内没提团队时继承"适用团队"段 —— 这是**推定**，
  不是原文承诺，视图里用继承来的条目与本节自带的条目无法区分（下游只需"范围"这件事本身）。