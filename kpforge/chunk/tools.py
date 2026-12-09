"""Chunking-station tools.

Implemented for real in v0: `chunk_structural` (c1), `chunk_validate`.
Specified but not implemented: `chunk_model_split` (c2), `chunk_topic` (c3),
`chunk_score` (LI/SD/Pen). They are registered because a skeleton without the
agent-facing schema is not a skeleton — and an unimplemented tool must fail with
`not_implemented`, never silently return a plausible lie.
"""

from __future__ import annotations

import threading
from typing import Any

from ..core.tool import ToolRegistry, tool
from ..core.types import (
    CostClass, ToolError, ToolErrorCode, ToolFailure, ToolResult, fail,
)
from ..parse.base import ParsedDocument
from .select import select_partition
from .structural import (
    Partition, chunk_structural, estimate_tokens, structural_units,
    validate_partition,
)


def _load_doc(ctx: Any, document: dict[str, Any] | None) -> ParsedDocument:
    if document is not None:
        return ParsedDocument.from_delivery(document)
    cached = ctx.state.get("document")
    if cached is None:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                        message="no document supplied and none in ctx.state")
    return cached if isinstance(cached, ParsedDocument) else ParsedDocument.from_delivery(cached)


@tool(
    name="chunk_structural",
    description=(
        "c1_structural 候选：零 LLM 纯物理结构切分。按单元表贪心累积到 token 上限，"
        "边界不落在单元内部（仅单元自身超长时才拆并标记）。"
    ),
    params={
        "type": "object",
        "properties": {
            "token_limit": {"type": "integer", "default": 2000},
            "section_first": {"type": "boolean", "default": True},
            "pseudo_headings": {"type": "boolean", "default": True,
                                "description": "编号伪标题（`2、执行/判断标准`）当可切边界"},
            "document": {"type": "object", "description": "四件套；省略则用 ctx.state 里已解析的文档"},
        },
    },
    returns="partition（candidate/representation/k/boundaries/chunks）",
    tags=["chunk", "candidate", "c1"],
    deterministic=True,
    idempotent=True,
)
def _chunk_structural(ctx: Any, token_limit: int = 2000,
                      section_first: bool = True,
                      pseudo_headings: bool = True,
                      document: dict[str, Any] | None = None) -> ToolResult:
    try:
        doc = _load_doc(ctx, document)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="chunk_structural", error=exc.error)

    part = chunk_structural(doc, token_limit=token_limit,
                            section_first=section_first,
                            pseudo_headings=pseudo_headings)
    problems = validate_partition(part, doc)
    ctx.snapshot.write("partition_c1_structural", {
        "k": part.k, "problems": problems, "boundaries": part.boundaries()})
    return ToolResult(
        ok=not problems,
        tool="chunk_structural",
        data={"partition": part.to_dict(), "problems": problems,
              "representation": part.representation},
        error=ToolError(code=ToolErrorCode.GATE_FAILED,
                        message="partition failed structural validation",
                        detail={"problems": problems}) if problems else None,
    )


@tool(
    name="chunk_select_partition",
    description=("从多个候选分区里选一个可交付的：G1–G6 门禁（覆盖/孤儿/跨节/单元边界/"
                 "超长/碎块）+ 确定性排序；硬缺陷永不靠分数翻案。纯离线，0 次模型调用。"),
    params={
        "type": "object",
        "properties": {
            "partitions": {"type": "array"},
            "scores": {"type": "object"},
            "floor_tokens": {"type": "integer"},
            "floor_ratio": {"type": "number",
                            "description": "预算下限比例：有效下限 = max(floor_tokens, ratio×T_max)"},
            "k_target": {"type": "integer"},
            "document": {"type": "object",
                         "description": "四件套；省略则用 ctx.state 里已解析的文档"},
        },
        "required": ["partitions"],
    },
    returns="selection（selected/status/gates/ranking/warnings）",
    tags=["chunk", "gate", "select"],
    deterministic=True,
)
def _chunk_select_partition(ctx: Any, partitions: list[dict[str, Any]],
                            scores: dict[str, dict[str, Any]] | None = None,
                            floor_tokens: int = 0,
                            floor_ratio: float = 0.0,
                            k_target: int | None = None,
                            document: dict[str, Any] | None = None) -> ToolResult:
    try:
        doc = _load_doc(ctx, document)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="chunk_select_partition", error=exc.error)

    cands: list[tuple[str, Partition]] = []
    for i, raw in enumerate(partitions):
        part = Partition.from_dict(raw)
        name = raw.get("name") or raw.get("candidate") or f"cand{i}"
        part.candidate = name
        cands.append((name, part))
    out = select_partition(doc, cands, scores=scores or {},
                           floor_tokens=floor_tokens, floor_ratio=floor_ratio,
                           k_target=k_target)
    ctx.snapshot.write("select_partition", {
        "selected": out["selected"], "status": out["status"],
        "relaxed_gates": out["relaxed_gates"], "warnings": out["warnings"]})
    failure = None
    if out["selected"] is None:
        failure = ToolError(
            code=ToolErrorCode.GATE_FAILED,
            message="no candidate passed the structural gates",
            detail={"failed_gates": {c["name"]: c["failed_gates"]
                                     for c in out["candidates"]}})
    return ToolResult(ok=out["selected"] is not None,
                      tool="chunk_select_partition", data=out, error=failure)


@tool(
    name="chunk_units",
    description="导出单元表（物理结构单元及其字符区间），供 c2/c3 与调试使用。",
    params={"type": "object", "properties": {
        "document": {"type": "object"}}},
    returns="units[]",
    tags=["chunk", "inspect"],
    deterministic=True,
)
def _chunk_units(ctx: Any, document: dict[str, Any] | None = None) -> ToolResult:
    try:
        doc = _load_doc(ctx, document)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="chunk_units", error=exc.error)
    units = structural_units(doc)
    for u in units:
        u["tokens"] = estimate_tokens(u["text"])
    return ToolResult(ok=True, tool="chunk_units",
                      data={"units": units, "unit_count": len(units),
                            "total_tokens": estimate_tokens(doc.content_md)})


@tool(
    name="chunk_validate",
    description="AN-2 等价的结构校验：单调、无重叠、无空洞、全覆盖、块长在范围内。",
    params={
        "type": "object",
        "properties": {
            "partition": {"type": "object"},
            "document": {"type": "object"},
        },
        "required": ["partition", "document"],
    },
    returns="problems[]",
    tags=["chunk", "gate"],
    deterministic=True,
)
def _chunk_validate(ctx: Any, partition: dict[str, Any],
                    document: dict[str, Any]) -> ToolResult:
    doc = ParsedDocument.from_delivery(document)
    chunks = partition.get("chunks", [])
    part = Partition(
        candidate=partition.get("candidate", "?"),
        representation=partition.get("representation", "?"),
        chunks=[],
    )
    from .structural import Chunk

    for c in chunks:
        part.chunks.append(Chunk(
            chunk_id=c["chunk_id"], start=c["start"], end=c["end"],
            text=c.get("text", ""), unit_from=c.get("unit_from", -1),
            unit_to=c.get("unit_to", -1),
            boundary_kind=c.get("boundary_kind", "structural")))
    problems = validate_partition(part, doc)
    return ToolResult(ok=not problems, tool="chunk_validate",
                      data={"problems": problems},
                      error=ToolError(code=ToolErrorCode.GATE_FAILED,
                                      message="structural validation failed",
                                      detail={"problems": problems}) if problems else None)


@tool(
    name="chunk_model_split",
    description=(
        "c2_model_split 候选：让模型自己在原文中选切点，K 也由模型定（仅用 "
        "K_cap=2*ceil(L/T_max) 兜底）。锚点用 head[MASK]tail 定位，五级降级对齐；"
        "超长文档自动切到 outline_guided 形态。大纲不外化，只进快照。"
    ),
    params={
        "type": "object",
        "properties": {
            "document": {"type": "object"},
            "form": {"type": "string", "enum": ["auto", "full", "outline_guided"],
                     "default": "auto"},
            "token_limit": {"type": "integer",
                            "description": "T_max；省略则用 config.chunk_token_limit"},
            "k_cap": {"type": "integer",
                      "description": "K 上界；省略则用 2*ceil(L/T_max)"},
        },
        "required": ["document"],
    },
    returns="partition, telemetry",
    max_tokens_per_call=40000,
    timeout_s=600.0,
    cost=CostClass.CHEAP_LLM,
    tags=["chunk", "candidate", "c2"],
    deterministic=False,
    idempotent=False,
)
def _chunk_model_split(ctx: Any, document: dict[str, Any] | None = None,
                       form: str = "auto", token_limit: int | None = None,
                       k_cap: int | None = None) -> ToolResult:
    from ..core.types import Cost
    from .model_split import c2_split

    doc = _load_doc(ctx, document)
    out = c2_split(ctx.llm, doc, config=ctx.config, form=form,
                   token_limit=token_limit, k_cap=k_cap)

    # 原始响应与大纳一律进快照（**只进快照**）：question_outline 是模型草稿，
    # 不进 partition、不进 chunk 文本、不传给下游。
    ctx.snapshot.write("c2_raw", out["raw"])
    telemetry = out["telemetry"]
    telemetry["reason"] = out["reason"]

    cost = Cost(prompt_tokens=telemetry["prompt_tokens"],
                completion_tokens=telemetry["completion_tokens"],
                calls=telemetry["llm_calls"])

    if out["partition"] is None:
        # 一个锚点都没定位成功：候选判无效，**不给一个看起来正常的空划分**
        telemetry["candidate_invalid"] = True
        return ToolResult(ok=False, tool="chunk_model_split", cost=cost,
                          data={"telemetry": telemetry},
                          error=ToolError(
                              code=ToolErrorCode.EMPTY_OUTPUT,
                              message="c2: no anchor could be resolved to a boundary",
                              detail={"telemetry": telemetry}))

    part = out["partition"]
    telemetry["candidate_invalid"] = False
    return ToolResult(ok=True, tool="chunk_model_split", data={
        "partition": part.to_dict(),
        "telemetry": telemetry,
    }, cost=cost)


@tool(
    name="chunk_topic",
    description="c3_topic 候选：句子单元 + 滑窗分批 topic 聚类 + 嵌套块（唯一无全局先验的候选）。",
    params={"type": "object", "properties": {
        "document": {"type": "object"},
        "batch_token_limit": {"type": "integer", "default": 4000,
                              "description": "滑窗 token 上限（W）；省略用 4000"},
        "token_limit": {"type": "integer",
                        "description": "T_max；省略则用 config.chunk_token_limit"},
        "k_cap": {"type": "integer",
                  "description": "K 上界；省略则用 2*ceil(L/T_max)"},
    }, "required": ["document"]},
    returns="partition, telemetry",
    max_tokens_per_call=60000,
    cost=CostClass.CHEAP_LLM,
    tags=["chunk", "candidate", "c3"],
    deterministic=False,
    idempotent=False,
)
def _chunk_topic(ctx: Any, document: dict[str, Any] | None = None,
                 batch_token_limit: int = 4000,
                 token_limit: int | None = None,
                 k_cap: int | None = None) -> ToolResult:
    from ..core.types import Cost
    from .topic import c3_split

    doc = _load_doc(ctx, document)
    out = c3_split(ctx.llm, doc, config=ctx.config,
                   batch_token_limit=batch_token_limit,
                   token_limit=token_limit, k_cap=k_cap)
    telemetry = out["telemetry"]
    telemetry["reason"] = out["reason"]
    # topic 标签与两级子块进快照：它们是 c3 的独特产出，重放/复核都要用到
    ctx.snapshot.write("c3_blocks", {"blocks": out["blocks"],
                                     "telemetry": telemetry})

    cost = Cost(prompt_tokens=telemetry.get("prompt_tokens", 0),
                completion_tokens=telemetry.get("completion_tokens", 0),
                calls=telemetry.get("llm_calls", 0))

    if out["partition"] is None:
        reason = out["reason"] or "unknown"
        code = (ToolErrorCode.INVALID_ARGS if reason.startswith("candidate_infeasible")
                else ToolErrorCode.EMPTY_OUTPUT)
        telemetry["candidate_invalid"] = True
        return ToolResult(ok=False, tool="chunk_topic", cost=cost,
                          data={"telemetry": telemetry},
                          error=ToolError(code=code,
                                          message=f"c3_topic: {reason}",
                                          detail={"telemetry": telemetry}))

    telemetry["candidate_invalid"] = False
    return ToolResult(ok=True, tool="chunk_topic", cost=cost,
                      data={"partition": out["partition"].to_dict(),
                            "telemetry": telemetry})


@tool(
    name="chunk_score",
    description=(
        "算 ChunkScore = w_bq*BQ + w_ss*SS + w_sd*SD_in_nats（τ-free、幅度版、加性），"
        "并把**每一个分量**落盘，"
        "使参数可离线重放标定。LI 走输入 token logprob；SD_div 未接真嵌入时明确标 unavailable。"
    ),
    params={
        "type": "object",
        "properties": {
            "partitions": {"type": "array", "items": {"type": "object"}},
            "document": {"type": "object"},
            "token_limit": {"type": "integer", "default": 2000},
            "n_tokens": {"type": "integer", "default": 150,
                         "description": "边界后取多长窗口算增量似然"},
            "tau_li": {"type": "number", "default": 0.5},
            "w_bq": {"type": "number", "default": 1.0,
                     "description": "切点干净度权重（单位 nats/边界）"},
            "w_ss": {"type": "number", "default": 1.0,
                     "description": "块内连贯度权重（单位 nats/边界）"},
            "w_sd": {"type": "number", "default": 1.0,
                     "description": "SD 权重（SD 已乘以 mean|Δ| 换算成 nats）"},
            "use_llm": {"type": "boolean", "default": True,
                        "description": "False 则不算 LI（只出 SD/Pen，零成本）"},
            "use_embedder": {"type": "boolean", "default": False,
                             "description": "False 则不接嵌入，SD_div 标为不可用"},
            "seam_table_note": {"type": "boolean", "default": True,
                                "description": "已固定行为：每次调用先算一张全文档接缝表，各候选查表（本参数无效果，仅为契约占位）"},
        },
        "required": ["partitions", "document"],
    },
    returns="components[], rows[], bias, identity_check",
    max_tokens_per_call=200000,
    cost=CostClass.EXPENSIVE_LLM,
    tags=["chunk", "score"],
    deterministic=False,
)
def _chunk_score(ctx: Any, partitions: list[dict[str, Any]],
                 document: dict[str, Any], token_limit: int = 2000,
                 n_tokens: int = 150, tau_li: float = 0.5,
                 w_bq: float = 1.0, w_ss: float = 1.0, w_sd: float = 1.0,
                 use_llm: bool = True,
                 use_embedder: bool = False) -> ToolResult:
    from .score import (build_components, compute_li, hash_ngram_embedder,
                        score_partitions)
    from .structural import partition_integrity, structural_units

    from ..core.types import Cost

    doc = _load_doc(ctx, document)
    meter: dict[str, int] = {"prompt_tokens": 0, "calls": 0}

    logprob_fn = None
    li_note = "LI disabled by caller"
    if use_llm:
        logprob_fn = _logprob_provider(ctx, meter)
        li_note = ("no LLMClient.logprobs_of available"
                   if logprob_fn is None else "")

    embed = None
    embed_label: str | None = None
    sd_note = "SD_div disabled by caller"
    if use_embedder:
        embed = _embed_provider(ctx, meter)
        if embed is None:
            embed = hash_ngram_embedder()
            embed_label = "hash_ngram_embedder (STAND-IN, not a real embedding model)"
            sd_note = "no embedding client: fell back to hash_ngram_embedder (a stand-in)"
        else:
            # 先探一次：嵌入服务挂了的话，**降级到 sd_dup 并标注**，
            # 而不是让整次打分失败。嵌入是 SD_div 的唯一输入，它一挂，
            # 78 条边界的 LI 就白算了 —— 但那不代表分数不能算。
            try:
                embed(["probe"])
            except Exception as exc:                      # noqa: BLE001
                embed = hash_ngram_embedder()
                embed_label = "hash_ngram_embedder (STAND-IN, not a real embedding model)"
                sd_note = (f"embedding endpoint unavailable "
                           f"({type(exc).__name__}); SD_div fell back to sd_dup + "
                           f"hash_ngram_embedder stand-in")
                meter["embed_failures"] = meter.get("embed_failures", 0) + 1
            else:
                embed_label = None
                sd_note = ""

    # 并行度由**端点池的容量**决定，不拍脑袋。端点并发 3 × 2 端口 = 6 就是上限；
    # 线程再多人也只是在信号量上排队，白占内存。
    workers = int(getattr(ctx.config, "li_max_workers", 0) or 0) \
        or int(getattr(ctx.config, "text_capacity", 1))
    # ---- 每文档一张接缝表：所有单元边界 + 所有候选切点，各算一次 Δ ----
    # 这是架构红利：成本 O(文档接缝数) 且**与候选数无关**，加候选不花钱；
    # 而且所有候选的 BQ/SS 都来自同一张表，可比性由构造保证。
    units = structural_units(doc)
    unit_positions = sorted({u["start"] for u in units} - {0})
    # **坐标系统一**：切点用的是 `cut_pos`（deco，含 "# " 前缀），单元起点是内容坐标，
    # 两者差一个前缀宽（标题 3 字符：61 vs 64）。所以"这个单元边界被当成切点了吗"
    # 必须用 `cut_pos` 比 —— 直接拿 `chunk.start` 去比单元 `start` 永远不相等，
    # 于是 SS 的排除项一次都没生效过（实测同一篇文档三个候选的 SS 全等）。
    all_cuts = sorted({c["chunks"][i]["start"] for c in partitions
                       for i in range(1, len(c.get("chunks") or []))})
    seam_positions = sorted(set(unit_positions) | set(all_cuts))
    seam_table: dict[int, Any] = {}
    if logprob_fn is not None and seam_positions:
        tbl = compute_li(doc.content_md, seam_positions, logprob_fn=logprob_fn,
                         n_tokens=n_tokens, tau_li=tau_li,
                         context_tokens=ctx.config.li_context_tokens,
                         delta_mode=ctx.config.delta_mode,
                         tau_delta=ctx.config.tau_delta, max_workers=workers)
        seam_table = {pos: b for pos, b in zip(seam_positions, tbl)}

    # ---- 换汇率（SD → nats）用**全文档接缝表**算一次，所有候选共用 ----
    # 取候选自己的 mean|Δ| 不是"换算"，而是往分数里加了一个与边界质量无关的量：
    # 实测同一批候选的 mean|Δ| 在 0.578~0.615 之间浮动，足以把第一名从 SE 更高的
    # 候选换掉。文档级常数才是单位换算该有的语义。
    doc_scale = None
    if seam_table:
        vals = [abs(b.delta) for b in seam_table.values()
                if getattr(b, "delta", None) is not None]
        if vals:
            doc_scale = round(sum(vals) / len(vals), 6)

    comps = []
    for raw in partitions:
        part = Partition.from_dict(raw)
        # 每个候选用自己的 T_max 算超长惩罚；请求里的 token_limit 只是兜底。
        # 用同一个值套所有候选，Pen 就变成常数，对排序没有任何作用。
        cand_limit = part.token_limit or token_limit
        cand_cuts = {c.start for c in part.chunks[1:]}
        integ = partition_integrity(doc, part)
        comp = build_components(
            doc.content_md, part, logprob_fn=logprob_fn, embed=embed,
            token_limit=cand_limit, n_tokens=n_tokens, tau_li=tau_li,
            context_tokens=ctx.config.li_context_tokens,
            w_bq=w_bq, w_ss=w_ss, w_sd=w_sd, max_workers=workers,
            embed_label=embed_label, integrity=integ,
            tau_delta=ctx.config.tau_delta,
            seam_table=seam_table,
            # 内部边界 = 这个候选**没用上**的单元边界（按 deco→内容 映射排除切点）
            internal_seams=[u["start"] for u in units
                            if u["start"] != 0 and u["cut_pos"] not in cand_cuts],
            delta_scale=doc_scale)
        comps.append(comp)
        # 落盘：这份分量就是以后重放的全部输入
        ctx.snapshot.write(f"score::{part.candidate}", comp.to_dict())

    table = score_partitions(comps, w_bq=w_bq, w_ss=w_ss, w_sd=w_sd)
    table["delta_scale"] = doc_scale
    table["delta_scale_source"] = "document" if doc_scale is not None else "per_candidate"

    from .replay import identity_check
    ident = identity_check(comps)

    # ---- fail-closed：依赖挂了不能变成一个"看起来正常"的打分 ---- #
    li_total = sum(len(c.boundaries) for c in comps)
    li_available = sum(1 for c in comps for b in c.boundaries if b.available)
    li_cov = round(li_available / li_total, 4) if li_total else 0.0
    degraded: list[str] = []
    if use_llm and li_total and li_available == 0:
        degraded.append(
            "LI unavailable for every boundary (provider failure): the score is "
            "SD-only and MUST NOT be read as a ChunkScore result")
    elif use_llm and li_total and li_cov < 0.8:
        degraded.append(f"LI available for only {li_available}/{li_total} boundaries")

    # SS 缺失 = 分数退化成尺寸代理 -> 必须标 degraded 并让 bias 失效
    no_ss = [c.candidate for c in comps if c.ss is None]
    if no_ss:
        degraded.append(
            f"SS undefined for {len(no_ss)}/{len(comps)} candidates: a BQ-only score "
            f"is monotone in K (size proxy), so chunkscore is withheld for those")

    bias = dict(table["bias"])
    if degraded:
        # 偏置诊断的结论必须失效：它是"分量之间的关系"，分量没了就没有关系可言。
        bias["corr"] = None
        bias["tau_vs_k"] = None
        bias["insufficient"] = True
        bias["reason"] = "degraded run: " + "; ".join(degraded)
        table["bias"] = bias
    # 明确一句话，避免下一个人又把它当门禁读：|τ|≈1 才说明分数只是"数块数"，
    # 那时**禁止**用分数驱动择优（文档原文的 ≤-0.5 是失败信号，不是达标信号）。
    bias["reading"] = ("退化诊断，不是达标门槛：|tau_vs_k|≈1 说明分数只是 K 的代理，"
                       "此时禁止用它择优；τ≈0 只排除了这一种退化，"
                       "分数对不对要靠 chunk_label_agreement 的序数一致性来判。")

    payload = {
        "components": [c.to_dict() for c in comps],
        "table": table,
        "bias": bias,
        "degraded": bool(degraded),
        "degraded_reasons": degraded,
        "li_coverage": li_cov,
        # 只有"主端点 + LI 全覆盖 + 重放自证"三者都成立时，这份数才可用于标定。
        # 换端点算出的 Δ 与主端点不同源，结论可以看，阈值不能定。
        "calibration_eligible": bool(
            not degraded and li_total > 0 and li_available == li_total
            and ident.get("passed")),
        "identity_check": ident,
        "params": {"w_bq": w_bq, "w_ss": w_ss, "w_sd": w_sd, "tau_li": tau_li,
                   "n_tokens": n_tokens, "token_limit": token_limit,
                   "context_tokens": ctx.config.li_context_tokens},
        "providers": {
            "li": li_note or "LLMClient.logprobs_of (text_pool echo)",
            "li_pool": [e.base_url for e in getattr(ctx.config, "text_pool", ())],
            # LI 钉在单一端点（文档要求不得轮询），所以这里如实报那个端点，
            # 而不是报 "pool" —— 报 pool 会让跨文档可比性看起来比实际更好。
            "li_endpoint": _li_pin_endpoint(ctx).base_url,
            "li_endpoint_name": _li_pin_endpoint(ctx).name,
            # li_model_id：文档要求把它写进快照，否则跨文档的 LI 不可比而无人知晓。
            # 宁可报一个 "unknown (<原因>)"，也不要报个看起来很像真的模型名。
            "li_model_id": _li_model_id(ctx),
            "li_workers": workers,
            "li_ok_boundaries": li_available,
            "li_total_boundaries": li_total,
            "li_failures": meter.get("failures", 0),
            "sd_div": sd_note or (
                "LLMClient.embed (:8105 Qwen3-Embedding-0.6B)"
                + (f"; {meter['embed_truncated']} 块超 4096 token 已截断后嵌入"
                   if meter.get("embed_truncated") else "")),
        },
        "requirements_source": "none",
        "note": ("阈值未经真实文档标定：本工具只算数与落分量，不判通过。"
                 "参数标定走 chunk_replay_sweep（纯计算，不跑模型）。"),
    }
    return ToolResult(ok=True, tool="chunk_score", data=payload,
                      cost=Cost(prompt_tokens=meter["prompt_tokens"],
                                completion_tokens=0, calls=meter["calls"]))


def _li_pin_endpoint(ctx: Any) -> Any:
    """LI 固定端点解析（**唯一实现**，provider 与报告都调它）。

    设计文档要求「不得走 LLMPool 轮询（跨部署/跨版本 logprob 不可比）」。
    `config.li_pin` 是端点名；找不到就退回池内第一个并在 providers 里如实报告。
    """
    pool = list(getattr(ctx.config, "text_pool", ()))
    pin = getattr(ctx.config, "li_pin", None)
    if pin:
        for ep in pool:
            if ep.name == pin:
                return ep
    return pool[0]


def _li_model_id(ctx: Any) -> str:
    """解析 LI 固定端点实际服务的模型 id（失败则如实报 unknown+原因）。"""
    llm = getattr(ctx, "llm", None)
    ep = _li_pin_endpoint(ctx)
    try:
        return f"{llm._resolve_model(ep)} @ {ep.name}"
    except Exception as exc:                          # noqa: BLE001
        return f"unknown ({type(exc).__name__}: {exc})"


def _logprob_provider(ctx: Any, meter: dict[str, int]):
    """把 LLMClient 的 echo 包成 (prefix_text, n_tokens) -> (logprobs|None, why)。

    `meter` 累计真实 token 成本：LI 每个候选要 K 次前向，不记成本就等于藏账。
    """
    from ..core.types import Cost

    llm = getattr(ctx, "llm", None)
    if llm is None or not hasattr(llm, "logprobs_of"):
        return None
    # LI 是多线程并行的，meter 是共享可变状态 -> 必须有锁
    meter_lock = threading.Lock()

    # **LI 必须钉在单一端点上**。设计文档明确「不得走 LLMPool 轮询（跨部署/跨版本
    # logprob 不可比），li_model_id 写入快照保证跨文档跨时间可比」。
    # 我原先给它加了池故障转移（同权重不同端口），实测同一条边界重算抖动约 2e-5 ——
    # 数值上无碍，但"跨部署不可比"这条纪律是为了跨文档标定，不是为单次运行，
    # 所以这里退回固定端点：端点挂了就如实报 LI 不可用，不悄悄换端口。
    pin_ep = _li_pin_endpoint(ctx)
    def provider(prefix_text: str, n_tokens: int):
        """线程安全：LI 现在是多线程并行的，meter 必须加锁。"""
        try:
            vals, cost, why = llm.logprobs_of(prefix_text, n_tokens,
                                              endpoint=pin_ep)
        except Exception as exc:                     # noqa: BLE001
            with meter_lock:
                meter["failures"] = meter.get("failures", 0) + 1
            return None, f"{type(exc).__name__}: {exc}"
        with meter_lock:
            if isinstance(cost, Cost):
                meter["prompt_tokens"] = meter.get("prompt_tokens", 0) + cost.prompt_tokens
                meter["calls"] = meter.get("calls", 0) + (1 if cost.calls else 0)
            if not vals:
                meter["failures"] = meter.get("failures", 0) + 1
                return None, why
            meter["li_ok"] = meter.get("li_ok", 0) + 1
        return vals, ""

    return provider


def _embed_provider(ctx: Any, meter: dict[str, int]):
    """把 LLMClient.embed 包成 texts -> vectors。拿不到就返回 None（明说不可用）。

    **超长块必须先截断**：嵌入服务（Qwen3-Embedding）的上下文只有 4096 token，
    而切分允许"原子大表"整块保留（实测最长 7445 token）。整段直接送会被服务端 400
    拒掉，整篇候选的 SD 就跟着没了 —— 这不是"质量差"，是量测失败。
    截断对 `SD_div` 无伤：它只要判断块与块"像不像"，取开头足够代表；
    截断次数记进 `meter["embed_truncated"]`，落盘可见。
    """
    from ..core.types import Cost

    llm = getattr(ctx, "llm", None)
    if llm is None or not hasattr(llm, "embed"):
        return None
    from kpforge.chunk.structural import estimate_tokens

    cap = int(getattr(getattr(ctx.config, "embed_endpoint", None),
                      "max_prompt_tokens", 0) or 4000)
    meter_lock = threading.Lock()

    def _fit(text: str) -> str:
        n = estimate_tokens(text)
        if n <= cap:
            return text
        # 按字符比例缩，留 5% 余量给分词器差异
        keep = max(1, int(len(text) * (cap * 0.95) / n))
        with meter_lock:
            meter["embed_truncated"] = meter.get("embed_truncated", 0) + 1
        return text[:keep]

    def embed(texts: list[str]):
        vectors, cost = llm.embed([_fit(t) for t in texts])
        with meter_lock:
            if isinstance(cost, Cost):
                meter["prompt_tokens"] = meter.get("prompt_tokens", 0) + cost.prompt_tokens
                meter["calls"] = meter.get("calls", 0) + (1 if cost.calls else 0)
        return vectors

    embed.__name__ = "embed"
    return embed


@tool(
    name="chunk_replay_sweep",
    description=(
        "反事实重放：读已落盘的分量，扫参数（w_li/w_sd/tau_li/tau_sim），纯计算、不跑模型。"
        "内部先跑 identity_check —— 不通过则任何结论不可用。"
    ),
    params={
        "type": "object",
        "properties": {
            "components": {"type": "array", "items": {"type": "object"},
                           "description": "chunk_score 落盘的 components"},
            "variants": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["components", "variants"],
    },
    returns="identity_check, variants[], bias_by_variant, usable",
    cost=CostClass.FREE,
    tags=["chunk", "score", "replay"],
    deterministic=True,
)
def _chunk_replay_sweep(ctx: Any, components: list[dict[str, Any]],
                        variants: list[dict[str, Any]]) -> ToolResult:
    from .replay import Variant, sweep
    from .score import PartitionComponents

    comps = [PartitionComponents.from_dict(c) for c in components]
    if not comps:
        raise fail(code=ToolErrorCode.INVALID_ARGS, message="no components supplied")
    vs = [Variant(name=str(v.get("name") or f"v{i}"),
                  params=dict(v.get("params") or {}))
          for i, v in enumerate(variants)]
    if not vs:
        raise fail(code=ToolErrorCode.INVALID_ARGS, message="no variants supplied")
    result = sweep(comps, vs)
    ctx.snapshot.write("replay::sweep", result)
    return ToolResult(ok=True, tool="chunk_replay_sweep", data=result)


@tool(
    name="chunk_doc_view",
    description=(
        "生成全文视图 doc_view。术语/实体/结构锚点/背景约束，每条带 source_span；"
        "确定性、零模型调用、一次生成多块共用 —— 块内指代与专名的唯一依据。"),
    params={"type": "object", "properties": {"document": {"type": "object"}}},
    returns="doc_view",
    tags=["chunk", "context"],
    deterministic=True,
)
def _chunk_doc_view(ctx: Any, document: dict[str, Any] | None = None) -> ToolResult:
    from .context import build_doc_view

    try:
        doc = _load_doc(ctx, document)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="chunk_doc_view", error=exc.error)
    view = build_doc_view(doc)
    return ToolResult(ok=True, tool="chunk_doc_view", data={"doc_view": view})


@tool(
    name="chunk_contextualize",
    description=(
        "块级语境化：让每个块自己读得懂自己。补面包屑、前置行与块首背景块，"
        "并对指代/别名做就地标注（`原词（指：…）`，不删原文）；产出 resolved 分区，"
        "下游抽取只读它。纯规则、零模型调用；解不出的指代记 ambiguity，不猜。"),
    params={
        "type": "object",
        "properties": {
            "partition": {"type": "object"},
            "document": {"type": "object"},
            "doc_view": {"type": "object", "description": "可选，省一次重算"},
        },
        "required": ["partition"],
    },
    returns="resolved",
    tags=["chunk", "context"],
    deterministic=True,
)
def _chunk_contextualize(ctx: Any, partition: dict[str, Any],
                         document: dict[str, Any] | None = None,
                         doc_view: dict[str, Any] | None = None) -> ToolResult:
    from .context import build_doc_view
    from .resolve import contextualize_partition, verify_resolved

    try:
        doc = _load_doc(ctx, document)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="chunk_contextualize", error=exc.error)
    view = doc_view or build_doc_view(doc)
    part = Partition.from_dict(partition) if isinstance(partition, dict) else partition
    resolved = contextualize_partition(doc, part, view)
    problems = verify_resolved(doc, resolved)
    if problems:
        return ToolResult(ok=False, tool="chunk_contextualize",
                          error=ToolError(code=ToolErrorCode.GATE_FAILED,
                                          message="resolved self-check failed",
                                          detail={"problems": problems[:10]}))
    return ToolResult(ok=True, tool="chunk_contextualize",
                      data={"resolved": resolved})


def register(registry: ToolRegistry) -> None:
    for cls in (_chunk_structural, _chunk_select_partition, _chunk_units, _chunk_validate,
                _chunk_model_split, _chunk_topic, _chunk_score,
                _chunk_replay_sweep, _chunk_doc_view, _chunk_contextualize):
        registry.register(cls())
    # 两个**独立标签源**（与打分解耦）：判官看文本，探针真做一次下游抽取。
    # 它们单独可用，也可以一起用；一致性由 chunk_label_agreement 校验。
    from .labels import _chunk_label_agreement, _chunk_preference_judge
    from .probe import _chunk_downstream_quality

    registry.register(_chunk_preference_judge())
    registry.register(_chunk_downstream_quality())
    registry.register(_chunk_label_agreement())