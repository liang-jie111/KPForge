"""抽取站点的工具面（对 agent 与对流水线同一套）。

设计约定：
  * **模型生成、规则裁决**。`extract_kp` 只负责把块交给模型并解析回来；所有
    "这条能不能进库"的判断都在 `referee.validate_atoms`（确定性、可单测）。
  * 模态表与 KS 逐字一致（`modalities.py`），这里不再有"Schema Registry 选类型"——
    8 个模态是**固定**的，选模态是模型在 prompt 里按判据做的事，不是工具参数。
"""

from __future__ import annotations

from typing import Any

from ..core.tool import ToolRegistry, tool
from ..core.types import CostClass, ToolError, ToolErrorCode, ToolResult
from .referee import validate_atoms


def _ni(name: str, why: str, next_step: str) -> ToolResult:
    return ToolResult(ok=False, tool=name, error=ToolError(
        code=ToolErrorCode.NOT_IMPLEMENTED, message=why, detail={"next": next_step}))


@tool(
    name="extract_kp",
    description=(
        "首轮知识点抽取：固定 prompt + 块级语境，从一块正文抽 0~N 个 atom，"
        "每个 atom 必须带块内行号（source_lines）。返回已过裁判的 atoms 与被拒记录。"
    ),
    params={
        "type": "object",
        "properties": {
            "chunk": {"type": "object",
                      "description": "切分产物里的一个块（含 content/tags/chunk_id）"},
            "doc_view": {"type": "object", "description": "全文视图（可选，补 doc 标题）"},
            "endpoint": {"type": "string", "description": "端点池名，默认 text"},
            "max_tokens": {"type": "integer", "default": 6000},
        },
        "required": ["chunk"],
    },
    returns="atoms[], dropped[], cost, cache_hit",
    max_tokens_per_call=20000,
    cost=CostClass.CHEAP_LLM,
    tags=["extract", "kp"],
    deterministic=False,
)
def _extract_kp(ctx: Any, chunk: dict[str, Any],
                doc_view: dict[str, Any] | None = None,
                endpoint: str = "", max_tokens: int = 6000) -> ToolResult:
    from .runner import extract_chunk

    got = extract_chunk(ctx, chunk, doc_view=doc_view, endpoint=endpoint,
                        max_tokens=int(max_tokens))
    if not got.get("ok"):
        return ToolResult(ok=False, tool="extract_kp", error=ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=f"抽取输出无法解析（{got.get('error')}）",
            detail={"raw_head": got.get("raw", "")[:400]}, retryable=True))
    return ToolResult(ok=True, tool="extract_kp", data={
        "atoms": got["atoms"], "dropped": got["dropped"],
        "raw_count": got.get("raw_count", len(got["atoms"])),
        "cost": got.get("cost") or {}, "cache_hit": bool(got.get("cache_hit")),
    })


@tool(
    name="extract_reflect",
    description=(
        "反思补充 Agent（有界）：lookup_view/read_range/scan_elements/segment_check/"
        "find_similar/add_kp|edit_kp|merge_kp/exclude；五条护栏：预算硬杀、no_progress 终止、"
        "出口锚定契约、max_kp_growth_ratio、全轨迹落盘。"
    ),
    params={
        "type": "object",
        "properties": {
            "chunk": {"type": "object"},
            "atoms": {"type": "array", "items": {"type": "object"}},
            "max_turns": {"type": "integer", "default": 3},
            "max_tool_calls": {"type": "integer", "default": 10},
        },
        "required": ["chunk", "atoms"],
    },
    returns="atoms[], turns, tool_calls, no_progress",
    max_tokens_per_call=120000,
    cost=CostClass.EXPENSIVE_LLM,
    tags=["extract", "agent"],
    deterministic=False,
)
def _extract_reflect(ctx: Any, chunk: dict[str, Any], atoms: list[dict[str, Any]],
                     max_turns: int = 5, max_tool_calls: int = 10,
                     doc_view: dict[str, Any] | None = None,
                     endpoint: str = "", trace_path: str = "") -> ToolResult:
    from .reflect import reflect_chunk

    got = reflect_chunk(ctx, chunk, atoms, doc_view=doc_view,
                        max_turns=int(max_turns), max_tool_calls=int(max_tool_calls),
                        endpoint=endpoint, trace_path=(trace_path or None))
    return ToolResult(ok=True, tool="extract_reflect", data={
        "atoms": got["atoms"], "added": got["added"], "edited": got["edited"],
        "merged": got["merged"], "excluded": got["excluded"],
        "turns": got["turns"], "tool_calls": got["tool_calls"],
        "stop_reason": got["stop_reason"], "growth_ceiling": got["growth_ceiling"],
        "cost": got["cost"],
    })


@tool(
    name="extract_gate",
    description=(
        "出口裁定（确定性）：模态枚举/形态、summary 空壳、块内行号锚定、去重、增长比一次裁完。"
        "反思 agent 想加进来的 atom 也必须过这一关。"
    ),
    params={
        "type": "object",
        "properties": {
            "chunk": {"type": "object"},
            "atoms": {"type": "array", "items": {"type": "object"}},
            "phase": {"type": "string", "enum": ["round1", "reflect"], "default": "round1"},
            "base_count": {"type": "integer", "default": 0},
        },
        "required": ["chunk", "atoms"],
    },
    returns="atoms[], dropped[]",
    tags=["extract", "gate"],
    deterministic=True,
)
def _gate(ctx: Any, chunk: dict[str, Any], atoms: list[dict[str, Any]],
          phase: str = "round1", base_count: int = 0) -> ToolResult:
    kept, dropped = validate_atoms(
        atoms, str(chunk.get("content") or ""),
        chunk_id=str(chunk.get("chunk_id") or "chunk"),
        phase=phase, base_count=int(base_count))
    return ToolResult(ok=True, tool="extract_gate",
                      data={"atoms": kept, "dropped": dropped})


def register(registry: ToolRegistry) -> None:
    for cls in (_extract_kp, _extract_reflect, _gate):
        registry.register(cls())