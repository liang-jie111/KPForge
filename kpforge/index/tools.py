"""Indexing-station tools (spec first)."""

from __future__ import annotations

from typing import Any

from ..core.tool import ToolRegistry, tool
from ..core.types import CostClass, SideEffect, ToolError, ToolErrorCode, ToolResult


def _ni(name: str, why: str, next_step: str) -> ToolResult:
    return ToolResult(ok=False, tool=name, error=ToolError(
        code=ToolErrorCode.NOT_IMPLEMENTED, message=why, detail={"next": next_step}))


@tool(
    name="index_embed",
    description="知识点向量化：调用本地 embedding 服务（Qwen3-Embedding-0.6B, dim=1024）。",
    params={
        "type": "object",
        "properties": {
            "texts": {"type": "array", "items": {"type": "string"}},
            "batch_size": {"type": "integer", "default": 32},
        },
        "required": ["texts"],
    },
    returns="vectors[]",
    cost=CostClass.GPU,
    tags=["index"],
    deterministic=True,
)
def _embed(ctx: Any, texts: list[str], batch_size: int = 32) -> ToolResult:
    return _ni("index_embed", "embedding 客户端未接入",
               "按 config 增补 embedding endpoint（10.112.2.46:8105），复用 LLMClient 的传输层")


@tool(
    name="index_write_es",
    description="写 ES：知识点 + provenance（doc_id / chunk_id / source_span / parser_version / candidate）。幂等写入。",
    params={
        "type": "object",
        "properties": {
            "kps": {"type": "array", "items": {"type": "object"}},
            "index": {"type": "string", "default": "kp_v1"},
        },
        "required": ["kps"],
    },
    returns="written, conflicts",
    side_effect=SideEffect.EXTERNAL_IO,
    tags=["index", "es"],
    deterministic=False,
    idempotent=True,
)
def _write_es(ctx: Any, kps: list[dict[str, Any]],
              index: str = "kp_v1") -> ToolResult:
    return _ni("index_write_es", "ES 客户端未接入",
               "先固化 §5.6 的 ES 文档结构，再用 doc_id+chunk_id+kp_hash 做幂等键")


def register(registry: ToolRegistry) -> None:
    for cls in (_embed, _write_es):
        registry.register(cls())