---
id: chunk_select_partition
title: select-partition：门禁 + 排序选一个可交付的分区
kind: chunk
impl: kpforge.chunk.tools:_chunk_select_partition
params:
  type: object
  properties:
    partitions:
      type: array
    scores:
      type: object
    floor_tokens:
      type: integer
    floor_ratio:
      type: number
      description: 预算下限比例：有效下限 = max(floor_tokens, ratio×T_max)
    k_target:
      type: integer
    document:
      type: object
      description: 四件套；省略则用 ctx.state 里已解析的文档
  required:
  - partitions
returns: selection（selected/status/gates/ranking/warnings）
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
- gate
- select
note: ''
---

从多个候选分区里选一个**可交付**的。分两步，先结构后质量。

## 为什么不能只靠 ChunkScore

`SE = mean_I − mean_S` 是对切点取平均：块越少、平均值越好看。真实语料上
`τ(chunkscore, probe) ≈ −0.05`（v9 实测 −0.048），拿它当主排序键会把最差的粗粒度分区
排第一。所以硬缺陷用门禁淘汰，分数只在**过了门禁的候选之间**做偏好。

## 门禁（全部纯离线、0 次模型调用）

| 门禁 | 抓什么 | 判据 | 可放宽 |
|---|---|---|---|
| G1 | 覆盖/连续性 | 首块 start=0、末块 end=char_count、相邻 end==start、块非空、`content_md[start:end]==text` | **否** |
| G2 | 孤儿标题 / 纯标题块 | `orphan_heading_chunks` / `heading_only_chunks` 非空 | **否** |
| G3 | 跨节 | `cross_section_chunks_by_section` 非空（`None`=量不出来，记 not_applicable，**不当 0**） | 是 |
| G4 | 切点落在单元内部 | `cuts_off_unit_edge` 非空 | 是 |
| G5 | 超长块 | `> T_max` 且不在豁免范围；**硬上限 3×T_max** 永不豁免 | 是 |
| G6 | 碎块 | `tiny_chunks`，**豁免结构固有小块**（见下）；`floor_tokens=0` 且 `floor_ratio=0` 记 not_applicable | 是 |

G6 豁免（`tiny_exempt_structural`）：块的区间 == 一个**最小结构原子区间**（`labelled_spans_of`：
节区间再按编号伪标题切一层），或它所在的那个原子本身小于下限 —— 这种块**不可能**再长大
（长大只能跨节或跨子节，前者被 G3 禁止）。实测事故：`--floor-ratio 0.2`（140 token）在一篇有
`一、适用团队`（47 字）的真实文档上把**所有候选**都判成 G6 失败，于是阶梯一路放宽、门禁等于白设。
真正该抓的是"**在一个子节里**切出来的小碎块"。

口径从"节"改成"最小结构原子"是 2026-11 的修正：伪标题切出来的
「`2、执行/判断标准` + 表」607 token 按旧口径被判碎块，于是 c1 出局、c2 当选 ——
而 c2 的切点比业务金标少一刀（4/6 对 5/6）。门禁不该毙掉正确的切点。

**预算下限有比例形式**：`floor_ratio`（有效下限 = `max(floor_tokens, floor_ratio × T_max)`）。
它存在的理由很具体：probe 的"块内混主题"按定义随切碎而下降，只靠 probe 排序会一路偏好碎块，
必须由门禁给"切碎"标价。实测（同一文档、旧 c3 把 `三、注意事项` 切成 163/159/109 token 三段）：

```
floor_ratio  0.20 → 只有 109 token 那段被判碎（G6 失败）
floor_ratio  0.25 → 163/159/109 三段全判碎（G6 失败）
修复后的 c3（该节 430 token 一块）在 0.35 以内都不挂 G6
```

G5 豁免：`split_kind="table_atomic"`、块内完整含表格区间（`_protected_spans`）、
块内完整含图片转录区间（`generated_block_spans`）。原子单元不可切，T_max 本来就是
"软上限"；但"可以超"不等于"可以无上限超"，所以有 3×硬顶。

## 「节」到底指哪一层（G3 的地基）

`section_heading_units` 从**最浅的标题层开始往下走，取第一个"标题数 ≥2"的层**：

| 文档形态 | 最浅层 | 生效的节 | 为什么 |
|---|---|---|---|
| `# 标题` + `## 一、…六、` | level 1（只有 1 个） | level 2 的 6 节 | 一个标题定义不了节边界 |
| `# 一、总则` + `# 二、细则` | level 1（2 个） | level 1 | 它本来就是两节 |

这条规则是被实测逼出来的：旧口径取"最浅层"，于是 `客户协商减免处理流程（一线版）` 的
"节"只有文档标题一个，c1@700 把 `## 三、减免策略` 和 `## 四、注意事项` 装进同一块，
而 **G3 因为"节只有 1 个"判不出跨节 —— 门禁全绿，切分却在混节**。改口径后同一份文档
不再有混节块（6 篇语料复验：混节块 0）。

配套的一条细则：**文首"只有标题没有正文"的前导不收口**。否则 `# 客户协商减免处理流程（一线版）`
会自成一个 19 字的纯标题块，抽取站拿它什么都抽不出来；它和第一节合成一块。带正文的短节
（`一、适用团队` + 47 字）**照旧收口** —— 那种合并才是真跨节，G3 必须抓。

## 名字与内容不许分家（所有候选共用的硬规则）

切点再漂亮，只要把"名字"切在上一块、把"内容"留在下一块，下游就抽不出能用的知识。三条规则
按顺序生效，`meta.caption_guard` 记录每一次搬动（`kind=heading|caption`）：

| 规则 | 抓什么 | 做法 |
|---|---|---|
| 标题守卫 | 块尾只剩一个标题行 | 切点前移到标题起点，标题与正文同进退；挪不动就丢这个切点 |
| **小标题守卫** | 块尾是一个**段落形态**的小标题（`2、执行/判断标准（20250528更）`） | 同上：切点前移到小标题起点 |
| **标签同块** | 超长表格被迫单独成块，它的名字（小标题/若干编号行）落在被打发走的那一段 | 名字与表格**合成一块**（表格本来就是原子块，T_max 是软上限） |

第三规则是被真事故逼出来的：`2、执行/判断标准（20250528更）` 是段落不是标题，表格 926 token
超过 T_max=700，于是 c1@700 把标题切片给了上一块，表格块开头就是 `| 流程节点 | 执行/判断标准 |`
—— 下游抽出一句**没有主语的"执行标准"**。只做前移还不够：前移之后那张表仍然超长、仍会被拆，
于是 `2、执行/判断标准` 变成一个 22 字的**孤立标签块**，表格照旧从表头开始。必须"名字跟着表格
走"才算真的修好。

### 模型候选（c2/c3）的收口修复

c2 刻意用 `snap_to_units=False`（信任模型锚点，不偷偷吸附），但这不等于"切点可以落在任何位置"。
切点交给 `partition_from_cuts` 后要过五道**合法性**检查，全部留痕：

| 检查 | 抓什么 | 做法 | 留痕字段 |
|---|---|---|---|
| 单元内部切点 | 切点落在一行/一段中间（实测 2361 落在 `2、使用提前结清AI助手的场景（20261009更）：` 内部，下一块以孤零零的 `：` 开头） | 挪到最近的单元边界（哪边近去哪边） | `cuts_repaired_inside_unit` |
| 纯标题块 | 切点紧跟文档大标题，切出一个只有 `# 标题` 的块 | 丢掉这个切点（标题并入下一块） | `cuts_unstuck_heading_only` |
| 名字与内容分家 | 切点停在标题/小标题之后（见上表） | 前移到标题/小标题起点 | `heading_guard` / `caption_guard` |
| 一组并列项被拆散 | 切点落在同一组编号项内部（`四、注意事项` 8 条被切成 1–2 / 3–8），下一块以 `3、…` 开头，读者不知道这是谁的第 3 条 | 组本身放得进 T_max 时，切点挪到组边界（哪边近去哪边）；组太长则允许切，但必须在**条目边界**切 | `cuts_list_guard` |
| 守卫被后续合并打回 | 空白块合并 / 过短丢点会**换一个位置留下**切点，守卫白做了 | 对**最终**切点再跑一遍（幂等），不变式与"哪条路径生成的切点"无关 | `cuts_label_guard` |

「编号并列项组」的判据（`structural._numbered_runs`）：连续、**编号递增**的顶层条目
（`1、` `2、` `3、`…），`（1）` 这类子项并入当前条目、不开启新组；尾随表格算最后一条的
正文（否则组边界会落在表头前，把表格单独切出去）。组之间被标题/表格/普通段落隔开即断开。

**组比 T_max 还长时必须切开**，切分修不好，只能靠语境化补位：块头会写
`【本块位置】本节并列项第 3–6 条（共 8 条；前 2 条在上一块，后 2 条在下一块）`。
这是 `resolved` 分区的 `list_position` 字段，与原文逐字无关（属于块头元数据）。

守卫查表一律用 **`cut_pos`（装饰前缀起点）**做键，不用内容起点 —— 用内容起点做键时，
"块首正好是标题/小标题"的切点查不到单元，守卫会静默跳过（实测 c2 的小标题守卫就这么失效过，
切点明明在 2364（表格起点）却没被拉回 2335）。

prompt 侧同步补了硬约束（`model_split._format_rules` 第 5、6 条）：切点必须落在行首、
大标题不单独成块、小标题与其表格/列表同块、编号并列项整组同块且只在条目之间切。

**修完之后**（同一份文档重新冻结，`_frozen/list-recheck`）：

```
             修前                                              修后
c2@700  G2(纯标题块) G4(切在单元内部) G6(74tok碎块)          k=7 全过
c3@700  G2(纯标题块) G3(混节) G6(三处碎块)                    k=7 全过
```

而且三者收敛到**同一份切分**：`四、注意事项` 8 条并列项完整一块（498 tok）、
`三、减免策略` 两个"小标题 + 表格"各自成条（557 tok）、章节一一对应。也就是说：模型候选
现在能自己产出结构候选的质量，靠的不是 prompt 写得更好，而是**切点合法性被确定性规则兜住**。

判定"这是名字"的口径：整段只由编号行（`1、` `（2）` `2）`）或标题行组成、单行 ≤60 字、不以句号
结尾。按**行**判而不是按整段判 —— 一份文档常在表格前堆 3~4 个编号小标题，整段超过 60 字就会被
误判成正文。

全部淘汰时按 **G6→G5→G4→G3** 逐级放宽，G1/G2 **永不**放宽，结果标
`status="relaxed@Gx"` 与 `relaxed_gates`。宁可交付"已知放宽"，也不把硬缺陷抹平。

## 排序（确定性、逐层可比）

**口径（2026-06 修订）：跨 K 只认 probe；ChunkScore 只在同一个 K 的候选之间比。**

分成两层，因为 ChunkScore 是**逐边界加性求和**（`BQ = mean(−Δ) over cuts`、
`SS = mean(Δ) over internal seams`），不同 K 的项数不同、不在同一量纲：

1. **组间（不同 K）**：按该 K 组内**最好**的 `probe_health` —— 降序
2. **组内（同一 K）**：
   1. 有测量值的先排（probe 优先，没有才退回 chunkscore）
   2. `probe_health` —— 降序
   3. `chunkscore` —— 降序
   4. `max_chunk_tokens` —— 升序
   5. `|k − k_target|` —— 升序（`k_target` 未给则跳过）
   6. 候选名 —— 升序

`None` 一律**跳过该层**，绝不填 0：0 是"测得最差"，跳过是"没测"。

### 为什么改：`defect_rate` 移出梯子、ChunkScore 禁止跨 K

两件事都有实测依据（fixture 现在在 `tests/data/structure_broken/`）：

* **`defect_rate` 不在梯子里了。** 它是"切分 vs 节树"的一致性，**节树自己错时它
  会自洽地报 0**。`m3_mixed.md`（`三、`/`四、` 的 `##` 被删）把三节糊成一块 2380
  token，`defect_rate=0.0`、G1–G6 全过、旧口径 `status=ok`。节树可不可信改由
  **结构审计**判（见下一节），不由这个数判。
* **ChunkScore 不能跨 K 排序。** 它的"BQ/SS 对偶"本意就是做成 K 中性，但依赖 Δ
  把真缝判准；实测 Δ 在 6 条真节缝上的平均排名是 **9.2/32**，而 m3 吞掉的 `三、`、
  `四、` 恰好被 Δ 判成"连续"（排名 17/32、16/32）→ 吞节让 BQ、SS **双升**：m3（K=4）
  得 **1.5761**，击败原稿（K=6）的 **1.4532**。跨 K 比较正好踩在这个坑上。
* **probe 是唯一能跨 K 的语义评判**：它问的是"这块里的知识抽得出来吗"，与 K 无关。
  代价是单次读数不稳（同一原文三次运行 `0.3188 / 0.3188 / 0.6329`），所以跨 K 结论
  要求 **n ≥ 2** 次重复、报均值 + 极差（`score-frozen --probe --probe-repeats 2`，
  极差 > 0.15 标 `probe_unstable`）。

## 结构审计（`audit`，纯规则、0 次模型调用）

`doc_view.stats.structure_audit` 用**正文**审**节树**，与切分无关：

| 信号 | 含义 | 实测 |
|---|---|---|
| `numbering_orphans` | 正文写着 `三、`，节树里没有这一节 | m3 = 2，纯文本 = 6 |
| `empty_leaf_sections` | 叶子节只有标题、没有正文（假标题特征） | m1 = 2 |
| `no_sections` | 一个节都没认出来 | 纯文本 v1 |

**`trusted=False` 分两种，不能混成一个布尔量**（混了会出两种错）：

| 情况 | `blocking` | 处理 | 实测 |
|---|---|---|---|
| 纯文本/扫描件（`sections==0`） | `[]` | 节树不当参照（G2/G3 标 `not_applicable: no_structure`），**选择照常**，由 G1/G4/G5/G6 + probe 决定 | v1：`status=ok`，选出 `c3_topic@3000` |
| 节树自相矛盾（`numbering_orphans` / `empty_leaf_sections`） | 非空 | **踢掉由节树派生的候选（`c1*`）**，其余候选照常排；若一个不剩 → `status=degraded_structure`、`selected=None` | m3：c1 被踢，只剩 c1 时拒选 |

`no_sections` 不阻断的理由：纯文本文档本来就没有标题层级，那是**正常输入**，也正是
`c2/c3` 存在的理由。把它判死，扫描件语料就永远选不出东西。反过来，节树自相矛盾时
c1 的切点全建立在错的节上，必须踢掉 —— 实测 m3 三节糊一块、缺陷率 0.0、G1–G6 全过，
只有这条路能拦住它。

`degraded_structure` 时下游 `resolve-selected` 报 `selection.json 没有 selected 字段
（status 可能不是 ok）`并停下 —— 坏结构的文档不会被交付出去。
**不传 `audit` 就不判**（旧调用方行为不变，但也就没有这层保护）。

注意审计必须放过无害扰动：`m2_flat_levels.md`（`##`→`###`）判 `trusted=True`，
因为原稿本来就没有嵌套，"层级被压平"没有改变任何切点。

### 纯文本上实测：ChunkScore 会把最差的分区排第一

`tests/data/structure_broken/v1_no_md.txt`（去掉全部 `#` 的原稿）冻结后：

```
candidate                k   chunkscore   probe(2 次均值)
c1_structural@3000       2      1.0602    0.0628    ← 一刀不切的粗块
c2_model_split@3000      4      0.3506   -0.1023    ← 过不了 G6（碎块）
c3_topic@3000            4      0.7467    0.2611    ← 选出
```

ChunkScore 把 **K=2 的粗块排第一**（1.0602），而 probe 说它最差（0.0628）—— 因为
K=2 只有一条边界，项数少反而"干净"。这就是"跨 K 只认 probe"要解决的问题，
`score_prefers_fewer_cuts` 同时在警告里报了出来。

## 诊断

`warnings`：`structure_audit_failed`（节树不可信 ⇒ 不产出 selected）、
`score_prefers_fewer_cuts`（corr(score,k) ≤ −0.3，说明分数在偏好粗粒度）、
`selected_has_nonpositive_probe_health`、`degraded_measurement`（probe 块数 <3 或 k≤2）、
`disagreement`（**同一 K 内** probe 与 chunkscore 选了不同赢家；跨 K 不再比，因为不可比）。

`score_vs_k_corr` 一并返回，但读它时注意：它天然是"跨 K"的相关系数，**只作诊断**，
不参与定序。

## 实测（`_frozen/提前结清处理流程-一线版-v10`，真实 probe 标签）

> 口径注：下表是 **@700 多档时代**的测量，当时的排序梯子里还有 `defect_rate` 且
> ChunkScore 允许跨 K。今天这些候选走的是单档 `T_max=3000`，表头数字只作历史基线。

```
candidate             k   chunkscore   probe
c1_structural@1200    7      0.3348   0.3938   <- 选出
c1_structural@2000    6      0.5526   0.0815   <- ChunkScore 第一名，probe 第六
c2_model_split@700    7      0.3429   0.0690
c3_topic@700          7      0.3315   0.0992   （与 c2 切点相同，标 duplicate_of）
c1_structural@700     7      0.2838   0.0992
c1_structural@200    10      0.2370   0.1956
c1_structural@400     9      0.2167   0.0988
```

- `τ(chunkscore, probe) = −0.263`（probe 换成按字数加权口径后符号翻转），头名相反：
  ChunkScore 把最粗的 `c1@2000`（k=6）排第一，probe 把它排第六（0.0815，因为 82% 的字
  都落在"混主题块"里）；probe 的第一名是 `c1@1200`（0.3938），领先第二名 4 倍。
- `corr(chunkscore, k) = −0.794`、`τ(chunkscore, k) = −0.867` ⇒ `score_prefers_fewer_cuts`
  报警成立；同时报 `disagreement`（两个序的赢家不同）。
- 门禁先杀掉 `c1@200`（G5+G6）与 `c1@400`（G6），probe 再在活下来的候选里挑。

> 步子别迈太大：同一份数据上 `c3_topic@700` 曾以 0.4956 排第一，但那是因为子块边界被
> 全局放大、把一节切碎成了三块 —— 修掉后它掉到最后（0.1806）。**probe 也有粒度偏置**
> （见 `chunk_downstream_quality.md`）。所以门禁、两个序、`disagreement` 警告一个都不能省。

## 六篇语料上的复验（2026-06，`_frozen/` 全部基线）

单篇结论在真实语料上被放大成了一条明确的判断：**ChunkScore 目前不能当排序主键**。

| 指标 | 六篇合计 |
|---|---|
| ChunkScore 第一名 = 最少刀候选（`c1@2000`/`c1@1200`） | **6/6 篇** |
| probe 第一名 = 最细候选（`c1@200`） | 3/6 篇（其余是 `c2@700`/`c3@700`） |
| 选择结果 = probe 第一名 | 2/6 篇 |
| 每篇 `τ(chunkscore, probe)` | −0.714 … +0.200（5 篇负、1 篇微正） |
| 合并 42 个候选的 `τ(chunkscore, probe)` | **0.059** |
| 合并 `corr(chunkscore, k)` / `τ` | −0.262 / −0.337 |
| 选中候选带 `selected_has_nonpositive_probe_health` | 2/6 篇 |

两条推论：

1. **篇内偏序不稳**：同一篇里 ChunkScore 与 probe 的赢家几乎永远相反（一个要少切、一个
   要多切），5 篇的 τ 都在 −0.26…−0.71，唯一为正的那篇也只有 +0.200。这不是"略微
   不一致"，是两个序在度量不同的东西。
2. **篇间不可比**：合并后 τ 掉到 0.059 —— 各篇的分数水平不同，跨篇比较会把篇内信号抵消
   干净。所以"用 ChunkScore 在语料里给文档排序"这条路没有证据支持。
3. **结论对解析脏数据极其敏感**：《特殊产品减免办理说明》表头丢失时 τ 是 +0.619、
   补回表头后变 +0.200，头名也跟着换。任何"分数口径"的对比都必须在干净解析上做。

门禁（G1–G6）在语料上的实际作用反而是主要的：`--floor-ratio 0.25` 让 G6 成了主筛，
6 篇里 3 篇只剩 1–2 个候选过门。**门禁本身的尺度（下限比例）需要单独标定** ——
下限比例是"切碎的价"，价定得太高会把更好的候选挡在外面（详见
`chunk_downstream_quality.md` 的待办）。这条写进 `chunk_downstream_quality.md` 的待办里。

这张表就是下一步"换排序主键"的基线：候选集合、测量值、选择结果全部冻结在
`_frozen/<doc>/score_probe.json` + `selection.json`，改动后直接对比，不需要重跑模型。