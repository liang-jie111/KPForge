"""select-partition：从多个候选分区里选一个**可交付**的。

## 为什么需要它

候选（c1_structural / c2_model_split / c3_topic，各配不同 T_max）结构缺陷各不相同：

    c1@700   跨节 1 块、孤儿 0、最大块 875 token
    c2@700   跨节 1 块、孤儿 1 块
    c3@700   跨节 0、孤儿 0，但有 2 个碎块

而 ChunkScore 在真实语料上**排序能力为零**：`SE = mean_I − mean_S` 是对切点取平均，
切得越粗块越少、平均值越好看，于是 `τ(score, probe) ≈ −0.05`（v9 实测 −0.048）。
拿它当主排序键会把最差的粗粒度分区排在第一位。

所以选择分两步，**先结构后质量**：

1. **门禁（硬度）**：G1–G6，纯离线、零模型调用。硬缺陷（覆盖/连续性、孤儿标题）
   直接淘汰，不给分数翻案的机会 —— 一个块尾巴上挂着没有正文的标题，
   不是"分数略低"，是**这块知识不可用**。
2. **排序（偏好）**：过了门禁的候选按 probe 健康度（有则用，无则退回 chunkscore）
   再叠结构稳定性（缺陷率、最大块、|k−k_target|）。`None` 一律**跳过该层**，
   绝不填 0 —— 0 是"测得最差"，跳过是"没测"，把两者分开是这个模块的底线。

门禁全淘汰时不硬选：按 G6→G5→G4→G3 逐级放宽（G1/G2 **永不**放宽，那是硬缺陷），
并在结果里标 `status="relaxed@Gx"` 与放宽了哪些门禁。宁可交付一个"已知放宽"的分区，
也不要偷偷把硬缺陷抹平。

## 判据来源

所有数值都来自 `structural.partition_integrity()` 与 `validate_partition()`，
不在这里另算一套 —— 度量和门禁必须同源，否则"修好了但门禁还是红"这种事没人查得清。
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from ..parse.base import ParsedDocument
from ..parse.image_text import generated_block_spans
from .structural import (
    Partition, _protected_spans, estimate_tokens, partition_integrity,
    labelled_spans_of, section_spans_of, validate_partition,
)

GATE_ORDER = ("G1", "G2", "G3", "G4", "G5", "G6")
# 放宽阶梯：只允许这几个门禁被放宽，G1（覆盖/连续）与 G2（孤儿标题）永不放宽。
RELAXABLE = ("G6", "G5", "G4", "G3")
HARD_OVERSIZE_RATIO = 3.0


def _cut_signature(part: Partition) -> tuple[int, ...]:
    return tuple(int(c.start) for c in part.chunks[1:])


def _gate_g1_coverage(doc: ParsedDocument, part: Partition) -> dict[str, Any]:
    """覆盖 + 连续性：分区必须**逐字符**盖满全文，且每块文本与原文逐字一致。"""
    problems = list(validate_partition(part, doc))
    chunks = list(part.chunks)
    if not chunks:
        problems.append("empty partition")
    else:
        for i, c in enumerate(chunks):
            if c.end <= c.start:
                problems.append(f"chunk {i}: zero/negative length [{c.start},{c.end})")
            if doc.content_md[c.start:c.end] != c.text:
                problems.append(f"chunk {i}: text != content_md[{c.start}:{c.end}]")
            if i + 1 < len(chunks) and chunks[i + 1].start != c.end:
                problems.append(f"chunk {i}/{i + 1}: gap or overlap "
                                f"({c.end} vs {chunks[i + 1].start})")
        if chunks[0].start != 0:
            problems.append(f"first chunk starts at {chunks[0].start}, not 0")
        if chunks[-1].end != doc.char_count:
            problems.append(f"last chunk ends at {chunks[-1].end}, "
                            f"document is {doc.char_count}")
    return {"gate": "G1", "ok": not problems, "problems": problems[:8],
            "checked": "coverage + contiguity + verbatim text"}


def _gate_g2_orphan(integ: dict[str, Any]) -> dict[str, Any]:
    """孤儿标题 / 纯标题块：**永不**放宽。标题与正文分家 = 那块知识读不懂。"""
    if not integ["atomicity_available"]:
        return {"gate": "G2", "ok": True, "not_applicable": True,
                "reason": integ["atomicity_reason"]}
    orphan = integ["orphan_heading_chunks"] or []
    head_only = integ["heading_only_chunks"] or []
    ok = not orphan and not head_only
    return {"gate": "G2", "ok": ok,
            "orphan_heading_chunks": orphan, "heading_only_chunks": head_only,
            "checked": "orphan heading / heading-only chunk"}


def _gate_g3_cross_section(integ: dict[str, Any]) -> dict[str, Any]:
    """跨节：一个块里混了两节（按"节"的唯一定义，见 `section_heading_units`）。

    不可用（`None`）时**不是 0**，而是"量不出来" —— 记为 not_applicable 且放行，
    因为把不可用当成通过/不通过都会歪曲排名。
    """
    cross = integ["cross_section_chunks_by_section"]
    if cross is None:
        return {"gate": "G3", "ok": True, "not_applicable": True,
                "reason": integ["atomicity_reason"]}
    return {"gate": "G3", "ok": not cross, "cross_section_chunks": cross,
            "section_level_max": integ["section_level_max"],
            "section_heading_count": integ["section_heading_count"]}


def _gate_g4_unit_edges(integ: dict[str, Any]) -> dict[str, Any]:
    off = integ["cuts_off_unit_edge"] or []
    return {"gate": "G4", "ok": not off, "cuts_off_unit_edge": off,
            "cut_count": integ["cut_count"]}


def _gate_g5_budget(doc: ParsedDocument, part: Partition, integ: dict[str, Any],
                    limit: int) -> dict[str, Any]:
    """超长块：允许原子单元（整张表 / 图片转录块）超限，但**不许超过 3×limit**。

    为什么豁免：一张 875 token 的表不可切（切开列含义就丢），T_max 是"软上限"，
    当初就写明"原子块可以超过它"。但"可以超"不等于"可以无上限超" ——
    硬上限 3×limit 用来兜住失控情形。
    """
    spans = _protected_spans(doc.content_md)          # 表格行区间（含被吸进来的标题）
    gen = generated_block_spans(doc)                  # 图片转录块区间
    chunks = list(part.chunks)
    over, exempt = [], []
    for i, c in enumerate(chunks):
        tok = estimate_tokens(c.text)
        if tok <= limit:
            continue
        atomic = (c.meta or {}).get("split_kind") == "table_atomic"
        has_table = any(s >= c.start and e <= c.end for s, e in spans)
        has_generated = any(s >= c.start and e <= c.end for s, e in gen)
        if tok > int(limit * HARD_OVERSIZE_RATIO):
            over.append({"chunk": i, "tokens": tok,
                         "reason": f"exceeds hard cap {HARD_OVERSIZE_RATIO}x limit"})
            continue
        if atomic or has_table or has_generated:
            exempt.append({"chunk": i, "tokens": tok,
                           "why": ("table_atomic" if atomic
                                   else ("contains_table" if has_table
                                         else "contains_generated_span"))})
            continue
        over.append({"chunk": i, "tokens": tok, "reason": "over T_max"})
    return {"gate": "G5", "ok": not over, "limit": limit,
            "oversize_chunks": over, "exempt_chunks": exempt,
            "max_chunk_tokens": integ["max_chunk_tokens"]}


def _gate_g6_tiny(integ: dict[str, Any], floor_tokens: int, *,
                 doc: Any = None, chunks: Sequence[Any] = ()) -> dict[str, Any]:
    """碎块：只在调用方**声明了下限**时才判（`floor_tokens=0` 表示没声明）。

    凭空定一个"块太小"的 token 数就是发明阈值；这个数必须在语料上标定。
    注意：`heading_only_chunks` 归 G2 管，这里不重复计。
    """
    if not floor_tokens:
        return {"gate": "G6", "ok": True, "not_applicable": True,
                "reason": "no floor_tokens declared by caller",
                "min_chunk_tokens": integ["min_chunk_tokens"]}
    tiny = [i for i in (integ["tiny_chunks"] or [])
            if i not in set(integ["heading_only_chunks"] or [])]
    # **结构固有的小块必须豁免**：一个块如果正好是一整节，或者它所在的那一节本身
    # 就小于下限，那它就**不可能**再长大 —— 长大只能跨节，而跨节是 G3 禁止的。
    # 不豁免的后果实测过一次：`--floor-ratio 0.2` 把**所有**候选都判成 G6 失败
    # （这篇文档的 `一、适用团队` 只有 47 字、标题块 65 字），于是阶梯一路放宽，
    # 门禁等于白设。真正该被 G6 抓的是"**在一节里**切出来的小碎块"。
    exempt: list[int] = []
    if doc is not None and chunks:
        # 用**最小结构原子**（节再按编号伪标题切一层）而不是"节"：`2、执行/判断标准`
        # 这类标签 + 表格本身就是能切出的最小块，它 607 token 也长不大 —— 再长只能跨节。
        # 用"节"当口径会把这种**正确**的切点判成碎块（实测 c1 因为这一条被 G6 毙掉，
        # 然后由 c2 胜出，而 c2 的切点比 c1 少一刀、金标命中更差）。
        spans = labelled_spans_of(doc)
        for i in tiny:
            ch = chunks[i]
            host = [(s0, e0) for s0, e0 in spans if s0 < ch.end and e0 > ch.start]
            if len(host) != 1:
                continue
            s0, e0 = host[0]
            # "正好是一整节"允许带**文首前导**：文档标题没有正文，chunker 会把
            # `# 客户协商减免处理流程（一线版）` 和 `## 一、适用团队` 合成一块
            # （分成两块只会得到一个 19 字的纯标题块）。这种块同样不可能再长大。
            same_as_section = (ch.end == e0 and ch.start <= s0)
            section_tokens = estimate_tokens(doc.content_md[s0:e0])
            if same_as_section or section_tokens < floor_tokens:
                exempt.append(i)
    tiny = [i for i in tiny if i not in set(exempt)]
    return {"gate": "G6", "ok": not tiny, "tiny_chunks": tiny,
            "tiny_exempt_structural": exempt,
            "floor_tokens": floor_tokens, "min_chunk_tokens": integ["min_chunk_tokens"]}


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def _ranking_key(row: dict[str, Any], *, k_target: int | None
                 ) -> tuple:
    """**同一个 K 组内**的排序列（跨 K 比较见 `_rank_rows`）。

    排序方向：
      1. 有测量值的先排（有 probe 用 probe，没有才退回 chunkscore）—— 绝不把"没测"当 0
      2. probe health —— 降序
      3. chunkscore —— 降序（**只在同 K 组内合法**，理由见 `_rank_rows`）
      4. max_chunk_tokens —— 升序
      5. |k − k_target| —— 升序（k_target 未给则跳过）
      6. 候选名 —— 升序（保证确定性）

    `defect_rate` **不在梯子里**：它是"切分 vs 节树"的一致性，**节树自己错时它会
    自洽地报 0**（实测 m3 三节糊成一块仍得 defect_rate=0.0、G1–G6 全过）。节树能
    不能当参照由 `structure_audit` 判，不由这个数判。
    """
    primary = row.get("probe_health")
    if primary is None:
        primary = row.get("chunkscore")
    score = row.get("chunkscore")
    k = row["integrity"]["k"]
    kmax = row["integrity"]["max_chunk_tokens"]
    return (
        0 if primary is not None else 1,                 # 有测量值的先排
        -(primary if primary is not None else 0.0),
        0 if score is not None else 1,
        -(score if score is not None else 0.0),
        kmax if kmax is not None else 0,
        0 if k_target is not None else 1,
        abs(k - k_target) if k_target is not None else 0,
        row["name"],
    )


def _rank_rows(rows: Sequence[dict[str, Any]], *,
               k_target: int | None) -> list[dict[str, Any]]:
    """**跨 K 只用 probe 定序；ChunkScore 只在同一个 K 的候选之间比。**

    这不是洁癖，是实测结论（`_scratch/plain/` 五份输入 + 语料）：

    * ChunkScore 是逐边界加性求和（`BQ = mean(−Δ)`、`SS = mean(Δ)`），不同 K 的
      分区项数不同，总分不在同一量纲：v1（K=2，整篇一块）的 1.0890 低是"项数少"，
      不是"切得差"，它那条唯一边界的 LI 甚至拿了满分 1.0。
    * BQ/SS 的"对偶"本意是做成 K 中性（`score.py` 的注释），但它依赖 Δ 把"该切的
      缝"判准。实测 Δ 在真缝上的排名是 9.2/32（前 1/3 命中 4/6），m3 吞掉的
      `三、`、`四、` 恰好被 Δ 判成"连续"（排名 17/32、16/32）→ 吞节让 BQ、SS **双升**，
      于是 m3（K=4）1.5761 **击败**原稿（K=6）1.4532。跨 K 比较正好踩在这个坑上。
    * probe 问的是"这块里的知识抽得出来吗"，与 K 无关，是唯一能跨 K 的语义评判。

    所以分两层：组间按组内最好的 probe；组内按 `_ranking_key`（probe → chunkscore）。
    """
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(int(row["integrity"]["k"]), []).append(row)

    def group_key(k: int) -> tuple:
        probes = [r["probe_health"] for r in groups[k] if r.get("probe_health") is not None]
        return (0 if probes else 1,
                -(max(probes) if probes else 0.0),
                0 if k_target is not None else 1,
                abs(k - k_target) if k_target is not None else 0,
                k)

    ordered: list[dict[str, Any]] = []
    for k in sorted(groups, key=group_key):
        ordered.extend(sorted(groups[k], key=lambda r: _ranking_key(r, k_target=k_target)))
    return ordered


def select_partition(
    doc: ParsedDocument,
    candidates: Sequence[tuple[str, Partition]],
    *,
    scores: dict[str, dict[str, Any]] | None = None,
    floor_tokens: int = 0,
    floor_ratio: float = 0.0,
    k_target: int | None = None,
    token_limit: int | None = None,
    audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """返回选择结果（JSON 可序列化，可落盘复核）。

    `candidates` 是 `(名字, 分区)`；`scores[name]` 可含 `probe_health` / `chunkscore` /
    `probe_blocks`。缺失即"没测"，不是 0。`floor_tokens=0` 表示不判碎块。

    `floor_ratio` 是**预算下限的比例**：有效下限 = `max(floor_tokens, floor_ratio *
    该候选的 T_max)`。它存在的理由很具体 —— probe 的"块内混主题"按定义随切碎而下降，
    光靠 probe 排序会一路偏好碎块；把"块必须用掉预算的一部分"作为门禁，
    才能给"切碎"标价（`floor_ratio=0.2` 即"一块至少装到 T_max 的 20%"）。

    `audit` 是 `doc_view.stats.structure_audit`（`context.structure_audit` 的产出）。
    它**不传就不判**（保持旧调用的行为）。传进来时分两种情况，**不能混成一个布尔量**：

    * `trusted=False` 但 `blocking=[]`（只有 `no_sections`）：纯文本文档，节树不存在
      是**正常输入**。G2/G3/defect_rate 失去参照 → 标 not_applicable，选择照常进行，
      由非树判据（G1/G4/G5/G6）+ probe 决定。c2/c3 正是为这种文档存在的。
    * `blocking` 非空（`numbering_orphans` / `empty_leaf_sections`）：**节树自相矛盾**，
      由节树派生的候选（c1 家族，名字以 `c1` 开头）不可信，直接踢出候选池。若踢完
      一个都不剩 → `status="degraded_structure"`、`selected=None`，下游停下。
      实测 m3：三节糊一块、缺陷率 0.0、全门禁通过 —— 只有这条路能拦住它。
    """
    if not candidates:
        return {"status": "no_candidate", "reason": "candidate list is empty",
                "selected": None, "candidates": []}

    scores = scores or {}
    limit = token_limit
    structure_trusted = True if audit is None else bool(audit.get("trusted"))
    blocking = list((audit or {}).get("blocking") or [])
    rows: list[dict[str, Any]] = []
    for name, part in candidates:
        lim = limit or int((part.meta or {}).get("token_limit") or 2000)
        eff_floor = max(int(floor_tokens), int(round(floor_ratio * lim)))
        integ = partition_integrity(doc, part, floor_tokens=eff_floor)
        entry = scores.get(name) or {}
        gates = [
            _gate_g1_coverage(doc, part),
            _gate_g2_orphan(integ),
            _gate_g3_cross_section(integ),
            _gate_g4_unit_edges(integ),
            _gate_g5_budget(doc, part, integ, lim),
            _gate_g6_tiny(integ, eff_floor, doc=doc, chunks=list(part.chunks)),
        ]
        if not structure_trusted:
            # 这两个判据的参照是节树；节树不可信时它们既不能证明"过"也不能证明"不过"，
            # 明确标成 not_applicable，而不是留一个看起来通过的 ok。
            for g in gates:
                if g["gate"] in ("G2", "G3"):
                    g["not_applicable"] = ("structure_audit_failed"
                                           if blocking else "no_structure")
        rows.append({
            "name": name,
            "candidate": part.candidate,
            "k": integ["k"],
            "token_limit": lim,
            "integrity": {k: integ[k] for k in (
                "defect_rate", "defect_chunks", "k", "max_chunk_tokens",
                "min_chunk_tokens", "cross_section_chunks",
                "cross_section_chunks_by_section", "orphan_heading_chunks",
                "heading_only_chunks", "cuts_off_unit_edge", "tiny_chunks",
                "split_kinds", "table_atomic_oversize", "section_level_max",
                "section_heading_count", "atomicity_available")},
            "gates": {g["gate"]: g for g in gates},
            "failed_gates": [g["gate"] for g in gates if not g["ok"]],
            "probe_health": entry.get("probe_health"),
            "chunkscore": entry.get("chunkscore"),
            "probe_blocks": entry.get("probe_blocks"),
            # 节树自相矛盾时，由节树派生的切分（c1）不可信：不进候选池
            **({"excluded": {"reason": "structure_audit_failed",
                             "blocking": blocking}}
               if blocking and str(name).startswith("c1") else {}),
        })

    # 同一切点集合 = **同一个分区**：只留第一个参与排名（名字用于追溯）。
    # 不折叠的后果是同一个分区以多个 T_max 的名字占满排名榜，看起来"支持者很多"，
    # 其实是一个候选（实测 c1@700/@1200/@2000 切点完全一致）。
    seen: dict[tuple[int, ...], str] = {}
    unique: list[dict[str, Any]] = []
    for row in rows:
        sig = tuple(int(c.start) for c in dict(candidates)[row["name"]].chunks[1:])
        keep = seen.get(sig)
        if keep is None:
            seen[sig] = row["name"]
            unique.append(row)
        else:
            row["duplicate_of"] = keep

    # ---- 门禁阶梯：先全严格，再按 RELAXABLE 逐级放宽 ---- #
    relaxed: list[str] = []
    selected: dict[str, Any] | None = None
    status = "no_candidate"        # 只有真选出来才改成 ok / relaxed@Gx

    # 被审计踢掉的候选不参与任何一级阶梯（`unique` 里已剔除）
    eligible = [r for r in unique if not r.get("excluded")]

    def passes(row: dict[str, Any], keep: Iterable[str]) -> bool:
        for g in row["failed_gates"]:
            if g not in keep:
                return False
        return True

    for step in ((), ("G6",), ("G6", "G5"), ("G6", "G5", "G4"),
                 ("G6", "G5", "G4", "G3")):
        pool = [r for r in eligible if passes(r, step)]
        if not pool:
            continue
        relaxed = [g for g in RELAXABLE if g in step]
        pool = _rank_rows(pool, k_target=k_target)
        selected = pool[0]
        status = "ok" if not step else f"relaxed@{relaxed[-1]}"
        break
    if selected is None:
        # 一个都选不出来：要么本来就没有候选（no_candidate），要么全是节树派生
        # 而被审计踢掉了（degraded_structure，无 selected 可交付）。
        status = ("degraded_structure"
                  if blocking and not [r for r in unique if not r.get("excluded")]
                  else "no_candidate")

    # ---- 排序轨迹（对所有通过该阶梯的候选，便于复核"为什么选它"） ---- #
    ranked = []
    if selected is not None:
        pool = _rank_rows([r for r in eligible if passes(r, relaxed)],
                          k_target=k_target)
        for rank, r in enumerate(pool, start=1):
            ranked.append({
                "rank": rank, "name": r["name"], "k": r["k"],
                "probe_health": r["probe_health"], "chunkscore": r["chunkscore"],
                # defect_rate 只作信息展示，**不参与定序**（节树错时它自洽地报 0）
                "defect_rate": r["integrity"]["defect_rate"],
                "max_chunk_tokens": r["integrity"]["max_chunk_tokens"],
                "ranking_key": list(_ranking_key(r, k_target=k_target)),
            })

    # ---- 诊断：分数与结构是否在互相打脸 ---- #
    warnings: list[str] = []
    if blocking:
        warnings.append("structure_audit_failed")     # 节树自相矛盾：c1 已踢出
    elif not structure_trusted:
        warnings.append("no_structure")               # 纯文本：节树不参与评判
    scored = [r for r in rows if r["chunkscore"] is not None]
    corr = _pearson([r["chunkscore"] for r in scored], [float(r["k"]) for r in scored])
    if corr is not None and corr <= -0.3:
        warnings.append("score_prefers_fewer_cuts")
    if selected is not None and selected["probe_health"] is not None \
            and selected["chunkscore"] is not None and selected["probe_health"] <= 0:
        warnings.append("selected_has_nonpositive_probe_health")
    if selected is not None:
        if (selected.get("probe_blocks") or 0) < 3 or selected["k"] <= 2:
            warnings.append("degraded_measurement")
        # 要和 **chunkscore 的全局第一名**比，不是只和排名表里的第二名比。
        # 实测漏报：选出的 `c1@1200`（score 0.3348）之外的第二名是 `c1@700`（0.2838），
        # 于是"没有分歧"—— 而 chunkscore 真正的第一名是 `c1@2000`（0.5526），
        # 它的 probe 只有 0.0815，排在第六。只看亚军会把最重要的分歧藏起来。
        # **只在同一个 K 内比**：跨 K 的 chunkscore 不可比（见 `_rank_rows`）。
        by_score = [r for r in ranked
                    if r["chunkscore"] is not None and r["k"] == selected["k"]]
        if by_score:
            top = max(by_score, key=lambda r: (float(r["chunkscore"]), -r["rank"]))
            if (top["name"] != selected["name"]
                    and top["probe_health"] is not None
                    and selected["probe_health"] is not None
                    and top["chunkscore"] > (selected["chunkscore"] or 0.0)):
                warnings.append("disagreement")     # probe 与 chunkscore 选了不同赢家

    return {
        "status": status,
        "relaxed_gates": relaxed,
        "selected": selected["name"] if selected else None,
        "selected_row": selected,
        "ranking": ranked,
        "warnings": warnings,
        "score_vs_k_corr": None if corr is None else round(corr, 4),
        # 节树能不能当参照：不可信时 status=degraded_structure，绝不产出 selected
        "structure_audit": audit,
        "floor_tokens": floor_tokens,
        "floor_ratio": floor_ratio,
        "k_target": k_target,
        "candidates": rows,
    }