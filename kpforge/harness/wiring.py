"""Wire-up: build the registry + a ready-to-run v0 pipeline."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from ..config import DEFAULT_CONFIG, Config
from ..core.budget import Budget
from ..core.context import RunContext
from ..core.gate import (
    GateChain, MinChunkCountGate, NonEmptyTextGate, RecordOnlyGate,
)
from ..core.tool import ToolRegistry


def build_registry() -> ToolRegistry:
    """Register every tool the project exposes.

    Same registry serves the deterministic v0 pipeline and a future agent
    (`registry.openai_tools()`).
    """
    from ..chunk import tools as chunk_tools
    from ..extract import tools as extract_tools
    from ..index import tools as index_tools
    from ..parse import tools as parse_tools

    registry = ToolRegistry()
    parse_tools.register(registry)
    chunk_tools.register(registry)
    extract_tools.register(registry)
    index_tools.register(registry)
    return registry


def new_context(doc_path: str | Path, *, config: Config | None = None,
                run_root: str | Path = "runs",
                max_tokens: int | None = None, llm: Any = None) -> RunContext:
    from ..llm.client import LLMClient

    cfg = config or DEFAULT_CONFIG
    # 秒级时间戳会撞：同一秒内跑多份文档会共用同一个 run_dir，trace 互相污染。
    # 后缀用随机短哈希，宁可多一个字段也不要静默合并两次运行。
    run_id = (f"{Path(doc_path).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
              f"-{uuid.uuid4().hex[:6]}")
    run_dir = Path(run_root) / run_id
    return RunContext(
        run_id=run_id,
        run_dir=run_dir,
        llm=llm if llm is not None else LLMClient(cfg),
        config=cfg,
        budget=Budget(global_limit=max_tokens,
                      limits={"parse_document": 300_000, "chunk_score": 200_000}),
    )


def build_v0_pipeline(ctx: RunContext, registry: ToolRegistry):
    """v0 deterministic pipeline: parse -> chunk(c1) . Gates are record-only until
    the thresholds are calibrated against real documents."""
    from ..harness.pipeline import Pipeline, StageSpec

    def stage_parse(c: RunContext, state: dict[str, Any]) -> dict[str, Any]:
        res = registry.call("parse_document", c, path=state["path"])
        res.unwrap()
        doc = res.data["document"]
        return {"document": doc,
                "document_path": state["path"],
                "route_trace": res.data.get("route_trace") or [],
                "parse_meta": doc.get("parse_meta") or {}}

    def stage_chunk_c1(c: RunContext, state: dict[str, Any]) -> dict[str, Any]:
        # If c2/c3 are registered but unimplemented we still run c1: a candidate
        # that cannot run must not silently become "no candidate".
        res = registry.call("chunk_structural", c,
                            document=state["document"],
                            token_limit=c.config.chunk_token_limit)
        res.unwrap()
        return {"partition_c1": res.data["partition"]}

    def stage_chunk_c2(c: RunContext, state: dict[str, Any]) -> dict[str, Any]:
        """c2 是 optional 而不是"可跳过"：重链路要求所有候选都跑过。

        失败（模型不可用、锚点全不可定位）时把失败原因写进 state，
        让下游和 report 都能看见"这个候选试过了但没成"，而不是静默少一个候选。
        """
        res = registry.call("chunk_model_split", c,
                            document=state["document"], form="auto",
                            token_limit=c.config.chunk_token_limit)
        if not res.ok:
            return {"partition_c2": None,
                    "c2_error": {"code": getattr(res.error, "code", None),
                                 "message": getattr(res.error, "message", "")},
                    "c2_telemetry": (res.data or {}).get("telemetry") or {}}
        return {"partition_c2": res.data["partition"],
                "c2_error": None,
                "c2_telemetry": res.data["telemetry"]}

    def stage_chunk_c3(c: RunContext, state: dict[str, Any]) -> dict[str, Any]:
        res = registry.call("chunk_topic", c, document=state["document"],
                            batch_token_limit=c.config.chunk_token_limit * 2)
        if not res.ok:
            return {"partition_c3": None,
                    "c3_error": {"code": getattr(res.error, "code", None),
                                 "message": getattr(res.error, "message", "")}}
        return {"partition_c3": res.data["partition"], "c3_error": None}

    def stage_score(c: RunContext, state: dict[str, Any]) -> dict[str, Any]:
        """把所有真的建出来的候选放在一起打分。"""
        parts = [state.get(k) for k in ("partition_c1", "partition_c2", "partition_c3")]
        parts = [p for p in parts if p]
        if len(parts) < 2:
            return {"score": None, "score_skipped": f"only {len(parts)} built",
                    "_stage_unused_reason": f"only {len(parts)} candidate(s) built; "
                                            "a single candidate has no comparison"}

        res = registry.call("chunk_score", c, document=state["document"],
                            partitions=parts, token_limit=c.config.chunk_token_limit,
                            use_llm=True, use_embedder=True)
        if not res.ok:
            return {"score": None,
                    "score_error": {"code": getattr(res.error, "code", None),
                                    "message": getattr(res.error, "message", "")},
                    "_stage_unused_reason": "chunk_score failed: "
                                            f"{getattr(res.error, 'message', '')}"}
        return {"score": res.data}

    stages = [
        StageSpec(name="parse", run=stage_parse,
                  gates=GateChain([NonEmptyTextGate(min_chars=ctx.config.min_parse_chars)])),
        StageSpec(name="chunk_c1", run=stage_chunk_c1,
                  gates=GateChain([RecordOnlyGate(MinChunkCountGate(min_k=1))])),
        StageSpec(name="chunk_c2", run=stage_chunk_c2, optional=True,
                  gates=GateChain([RecordOnlyGate(MinChunkCountGate(min_k=1))]),
                  trace_stage="chunk"),
        StageSpec(name="chunk_c3", run=stage_chunk_c3, optional=True,
                  gates=GateChain([RecordOnlyGate(MinChunkCountGate(min_k=1))]),
                  trace_stage="chunk"),
        # score 阶段暂时刻意**不设门**：ChunkScore 的验收阈值（LI/SD 权重、
        # corr<=-0.5 的适用范围）都还没在真实语料上标定，这时候编一个门出来
        # 只会让"通过"看起来像"达标"。等标定有了数据再补。
        StageSpec(name="score", run=stage_score, optional=True,
                  gates=GateChain([]), trace_stage="score"),
    ]
    return Pipeline(ctx, registry, stages)


def run_v0(doc_path: str | Path, *, config: Config | None = None,
           run_root: str | Path = "runs", resume: bool = False,
           max_tokens: int | None = None, llm: Any = None) -> dict[str, Any]:
    """`llm` 可注入：c2/c3/score 现在会真调模型，而测试必须离线可复现。

    不注入就按默认构造真实 client —— 生产路径不变，测试路径注入 stub。
    """
    registry = build_registry()
    ctx = new_context(doc_path, config=config, run_root=run_root,
                      max_tokens=max_tokens, llm=llm)
    pipeline = build_v0_pipeline(ctx, registry)
    state = pipeline.run({"path": str(doc_path)}, resume=resume)

    # ---- trace 契约：跑完就落一条，字段不全则标记 insufficient ----
    from .trace import TraceStore
    from .profile import build_profile

    doc = state.get("document") or {}
    built = [state.get(k) for k in ("partition_c1", "partition_c2", "partition_c3")]
    built = [p for p in built if p]
    # 清单里既要有"建成的"，也要有"试过没成的" —— 后者不许静默消失。
    candidates = [p.get("candidate") for p in built]
    attempted = {"c1_structural": True,
                 "c2_model_split": state.get("partition_c2") is not None
                 or state.get("c2_error") is not None,
                 "c3_topic": state.get("partition_c3") is not None
                 or state.get("c3_error") is not None}
    score = state.get("score") or {}
    stages = {
        "parse": {"used": True,
                  "route": ((state.get("parse_meta") or {}).get("parse_route") or "?"),
                  "chars": len(doc.get("content_md") or "")},
        "chunk": {"used": True,
                  "candidates": candidates,
                  "attempted": attempted,
                  "k_by_candidate": {p.get("candidate"): p.get("k") for p in built},
                  "representation_by_candidate":
                      {p.get("candidate"): p.get("representation") for p in built},
                  "c2_telemetry": state.get("c2_telemetry") or {},
                  "errors": {k: state.get(k) for k in
                             ("c2_error", "c3_error", "score_error")
                             if state.get(k)}},
        "score": {"used": score is not None,
                  # 契约要求分数与排名**全存**：正文可以只留指针，分数不行
                  "scores": {row["candidate"]: row["chunkscore"]
                             for row in (score.get("table") or {}).get("rows", [])
                             if row.get("chunkscore") is not None}
                  if score else {},
                  "ranking": (score.get("table") or {}).get("ranking") or []
                  if score else [],
                  "bias": (score.get("bias") if score else None),
                  "identity_check_passed":
                      (score.get("identity_check") or {}).get("passed")
                  if score else None},
    }
    item = pipeline.trace_item(doc_id=doc.get("doc_id") or Path(doc_path).stem,
                               source_path=str(doc_path), stages=stages,
                               meta={"run_id": ctx.run_id})
    store = TraceStore(ctx.run_dir)
    admission = store.append(item)
    items = store.load()
    profile = build_profile(items)

    return {
        "run_id": ctx.run_id,
        "run_dir": str(ctx.run_dir),
        "report": pipeline.report(),
        "document": state.get("document"),
        "partition_c1": state.get("partition_c1"),
        "partition_c2": state.get("partition_c2"),
        "c2_telemetry": state.get("c2_telemetry"),
        "score": state.get("score"),
        "trace": {"admission": admission, "summary": profile["trace_summary"]},
        "profile": profile,
        "budget": ctx.budget.report(),
    }