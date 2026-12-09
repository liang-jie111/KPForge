"""Shared value objects for the tool layer.

Everything that crosses a tool boundary MUST be JSON-serialisable, because the
same objects are later handed to an LLM as function-calling arguments/results.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Cost / side effects
# --------------------------------------------------------------------------- #


class CostClass(str, Enum):
    FREE = "free"              # no model, pure CPU
    CHEAP_LLM = "cheap_llm"    # small model / short prompt
    EXPENSIVE_LLM = "expensive_llm"
    GPU = "gpu"                # VLM over page images


class SideEffect(str, Enum):
    PURE = "pure"              # no I/O outside the run dir
    CACHE_WRITE = "cache_write"
    EXTERNAL_IO = "external_io"  # ES / object storage / network writes


class Cost(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    # populated for GPU/VLM steps so the ledger is comparable across classes
    page_count: int = 0

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            calls=self.calls + other.calls,
            page_count=self.page_count + other.page_count,
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


class SpanRef(BaseModel):
    """A character range inside `content.md` (the single anchoring baseline).

    `orig_*` is the back-reference into the source document, resolved through the
    parser's `span_map`. It is optional so that tools operating purely on MD can
    emit provenance without knowing about the original file.
    """

    doc_id: str
    start: int
    end: int
    orig_page: int | None = None
    orig_bbox: list[float] | None = None
    # provenance of the provenance: which tool produced this span
    produced_by: str | None = None

    def length(self) -> int:
        return self.end - self.start


class Provenance(BaseModel):
    spans: list[SpanRef] = Field(default_factory=list)
    # free-form but stable keys; used by gates and by human review
    notes: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Errors as data
# --------------------------------------------------------------------------- #


class ToolErrorCode(str, Enum):
    INVALID_ARGS = "invalid_args"
    NOT_FOUND = "not_found"
    UNSUPPORTED = "unsupported"
    MODEL_ERROR = "model_error"
    BUDGET_EXCEEDED = "budget_exceeded"
    GATE_FAILED = "gate_failed"
    EMPTY_OUTPUT = "empty_output"
    PARSE_FAILED = "parse_failed"
    TIMEOUT = "timeout"
    NOT_IMPLEMENTED = "not_implemented"
    INTERNAL = "internal"


class ToolError(BaseModel):
    """Errors travel as data so an agent can decide what to do next."""

    code: ToolErrorCode
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return f"[{self.code.value}] {self.message}"


# --------------------------------------------------------------------------- #
# Tool spec + result
# --------------------------------------------------------------------------- #


class ToolSpec(BaseModel):
    name: str
    version: str = "0.1.0"
    description: str
    params: dict[str, Any]              # JSON Schema for `kwargs` (strict by default)
    returns: str = ""
    cost: CostClass = CostClass.FREE
    # Declared worst-case tokens for ONE call. Required for the budget to be a
    # *pre*-call guard: without an estimate the registry can only discover the
    # overrun after the money is gone.
    max_tokens_per_call: int = 0
    side_effect: SideEffect = SideEffect.PURE
    deterministic: bool = True
    idempotent: bool = True
    # Execution policy, declared on the tool so the registry can enforce it
    # uniformly: an agent needs to know what it may run concurrently and how long
    # it may take before it can plan a step.
    parallel_safe: bool = True
    timeout_s: float = 30.0
    retries: int = 0
    tags: list[str] = Field(default_factory=list)
    examples: list[dict[str, Any]] = Field(default_factory=list)
    # 「模块:属性」—— 契约自检靠它核对"文档写的实现"真的存在存在。
    # 由装饰器在注册时写入真实声明位置，不是手填的。
    impl: str = ""

    def to_openai_function(self) -> dict[str, Any]:
        """Emit an OpenAI function-calling schema.

        This is the single hook that makes the whole tool layer reusable by a real
        agent harness later: v0 calls tools from deterministic code, v2 the same
        tools are advertised to a model with zero rewrites.
        """
        fn: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.params,
        }
        return {"type": "function", "function": fn}

    def manifest_row(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "cost": self.cost.value,
            "side_effect": self.side_effect.value,
            "deterministic": self.deterministic,
            "idempotent": self.idempotent,
            "parallel_safe": self.parallel_safe,
            "timeout_s": self.timeout_s,
            "retries": self.retries,
            "tags": self.tags,
        }


class ToolResult(BaseModel):
    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: ToolError | None = None
    provenance: Provenance = Field(default_factory=Provenance)
    cost: Cost = Field(default_factory=Cost)
    tool: str = ""
    cached: bool = False
    trace: dict[str, Any] = Field(default_factory=dict)

    def unwrap(self) -> dict[str, Any]:
        """Return data or raise — for deterministic v0 pipeline code."""
        if self.ok:
            return self.data
        raise ToolFailure(self.error or ToolError(
            code=ToolErrorCode.INTERNAL, message="unknown failure"))


class ToolFailure(Exception):
    def __init__(self, error: ToolError):
        super().__init__(str(error))
        self.error = error


# --------------------------------------------------------------------------- #
# Hashing helpers
# --------------------------------------------------------------------------- #


def stable_hash(obj: Any) -> str:
    """Deterministic hash used for cache keys and snapshot dedup."""
    if isinstance(obj, bytes):
        return hashlib.sha256(obj).hexdigest()
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


Representation = Literal["id", "anchor"]


def fail(code: ToolErrorCode, message: str,
         detail: dict[str, Any] | None = None,
         retryable: bool = False) -> "ToolFailure":
    """Raise-site helper. `ToolError` is pure data (it must stay JSON-serialisable
    for the agent), so the exception counterpart is `ToolFailure`."""
    return ToolFailure(ToolError(code=code, message=message,
                                 detail=detail or {}, retryable=retryable))