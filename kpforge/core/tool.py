"""Tool base class + registry.

Design rules that make this layer reusable by a future agent harness:
  * a Tool holds NO state; all runtime comes in through `RunContext`
  * a Tool declares its own JSON Schema, cost class and determinism
  * the registry is the only place that does accounting, tracing and error
    wrapping, so every tool gets budget enforcement + provenance for free
  * `Registry.openai_tools()` emits function-calling schemas directly
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, Iterable

from . import schema as jsonschema

from .types import (
    Cost,
    CostClass,
    Provenance,
    SideEffect,
    ToolError,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
    ToolSpec,
)


class Tool(ABC):
    spec: ToolSpec

    @abstractmethod
    def __call__(self, ctx: "RunContext", **kwargs: Any) -> ToolResult:
        ...

    # Optional hooks ------------------------------------------------------- #

    def cache_key(self, ctx: "RunContext", **kwargs: Any) -> str | None:
        """Return a stable key when the result is safely cacheable, else None."""
        return None

    def preflight(self, ctx: "RunContext", **kwargs: Any) -> None:
        """Validate args before spending money. Raise ToolFailure on bad input."""
        return None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # -- registration ------------------------------------------------------ #

    def register(self, tool: Tool) -> Tool:
        name = tool.spec.name
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = tool
        return tool

    def register_all(self, tools: Iterable[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def by_tag(self, *tags: str) -> list[Tool]:
        wanted = set(tags)
        return [t for t in self._tools.values() if wanted & set(t.spec.tags)]

    # -- agent-facing surface ---------------------------------------------- #

    def openai_tools(self, tags: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Function-calling schemas for a real agent. `tags` filters the set."""
        tools = list(self._tools.values())
        if tags:
            wanted = set(tags)
            tools = [t for t in tools if wanted & set(t.spec.tags)]
        return [t.spec.to_openai_function() for t in sorted(
            tools, key=lambda t: t.spec.name)]

    def manifest(self) -> list[dict[str, Any]]:
        return [t.spec.manifest_row() for t in
                sorted(self._tools.values(), key=lambda t: t.spec.name)]

    # -- invocation -------------------------------------------------------- #

    def call(self, name: str, ctx: "RunContext", **kwargs: Any) -> ToolResult:
        """Central choke point: args -> preflight -> budget -> run -> account -> trace.

        Everything a caller (deterministic pipeline or LLM agent) needs to be
        governed uniformly happens here, exactly once.
        """
        try:
            tool = self.get(name)
        except KeyError as exc:
            return ToolResult(ok=False, tool=name, error=ToolError(
                code=ToolErrorCode.NOT_FOUND, message=str(exc)))

        spec = tool.spec
        started = time.time()

        # 1) strict argument validation — an undeclared kwarg is a typo, not an
        #    extension, so it must fail loud and echo the allowed set.
        problems = jsonschema.validate(kwargs, spec.params)
        if problems:
            return self._fail(name, ToolError(
                code=ToolErrorCode.INVALID_ARGS,
                message=f"invalid arguments for {name}",
                detail={"problems": problems,
                        "allowed": sorted((spec.params.get("properties") or {}))}),
                started, ctx)

        # 2) tool-specific validation before any spend
        try:
            tool.preflight(ctx, **kwargs)
        except ToolFailure as exc:
            return self._fail(name, exc.error, started, ctx)
        except Exception as exc:
            return self._fail(name, ToolError(
                code=ToolErrorCode.INVALID_ARGS, message=str(exc)), started, ctx)

        # 3) budget gate (fail fast, before the call, using the declared estimate)
        try:
            ctx.budget.check(name, spec.max_tokens_per_call)
        except Exception as exc:
            err = getattr(exc, "error", None) or ToolError(
                code=ToolErrorCode.BUDGET_EXCEEDED, message=str(exc))
            return self._fail(name, err, started, ctx)

        # 4) run, honouring the declared retry/timeout policy
        result, error = self._invoke(tool, ctx, spec, kwargs)
        if error is not None:
            return self._fail(name, error, started, ctx)

        result.tool = name
        result.cost = result.cost or Cost()
        result.cost.calls = max(result.cost.calls, 1 if spec.cost != CostClass.FREE else 0)
        if result.cost.total_tokens or result.cost.calls:
            ctx.budget.charge(name, result.cost)
            result.trace.setdefault("budget_after", ctx.budget.spent(name))
            # post-hoc guard: the estimate may have been low. Report it so the run
            # aborts instead of continuing to spend on a blown budget.
            try:
                ctx.budget.check(name)
            except Exception as exc:
                err = getattr(exc, "error", None) or ToolError(
                    code=ToolErrorCode.BUDGET_EXCEEDED, message=str(exc))
                result.ok = False
                result.error = err

        result.trace.setdefault("duration_ms", round((time.time() - started) * 1000, 1))
        ctx.snapshot.event({
            "kind": "tool_call",
            "tool": name,
            "version": spec.version,
            "ok": result.ok,
            "error": result.error.model_dump() if result.error else None,
            "cost": result.cost.model_dump(),
            **result.trace,
        })
        return result

    def _invoke(self, tool: Tool, ctx: "RunContext", spec: ToolSpec,
                kwargs: dict[str, Any]) -> tuple[ToolResult | None, ToolError | None]:
        """Run the handler with timeout + bounded retries on retryable errors."""
        attempts = max(1, spec.retries + 1)
        last: ToolError | None = None
        for attempt in range(attempts):
            try:
                if spec.timeout_s and spec.timeout_s > 0:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(tool, ctx, **kwargs)
                        try:
                            out = future.result(timeout=spec.timeout_s)
                        except FutureTimeout:
                            future.cancel()
                            raise TimeoutError(
                                f"{spec.name} exceeded timeout_s={spec.timeout_s}") from None
                else:
                    out = tool(ctx, **kwargs)
            except ToolFailure as exc:
                # a typed failure keeps its code — this is what lets an agent react
                last = exc.error
                if not exc.error.retryable:
                    return None, last
                continue
            except TimeoutError as exc:
                last = ToolError(code=ToolErrorCode.TIMEOUT, message=str(exc),
                                 detail={"timeout_s": spec.timeout_s}, retryable=True)
                continue
            except Exception as exc:
                return None, ToolError(code=ToolErrorCode.INTERNAL, message=repr(exc),
                                       detail={"type": type(exc).__name__})
            if out is None:
                return None, ToolError(code=ToolErrorCode.INTERNAL,
                                       message=f"{spec.name} returned None")
            return out, None
        return None, last

    def _fail(self, name: str, error: ToolError, started: float,
              ctx: "RunContext") -> ToolResult:
        result = ToolResult(ok=False, tool=name, error=error,
                            trace={"duration_ms": round((time.time() - started) * 1000, 1)})
        ctx.snapshot.event({
            "kind": "tool_call",
            "tool": name,
            "ok": False,
            "error": error.model_dump(),
        })
        return result


def tool(
    name: str,
    description: str,
    params: dict[str, Any],
    *,
    cost: CostClass = CostClass.FREE,
    max_tokens_per_call: int = 0,
    side_effect: SideEffect = SideEffect.PURE,
    deterministic: bool = True,
    idempotent: bool = True,
    parallel_safe: bool = True,
    timeout_s: float = 30.0,
    retries: int = 0,
    returns: str = "",
    tags: Iterable[str] = (),
    examples: Iterable[dict[str, Any]] = (),
    version: str = "0.1.0",
) -> Callable[[Callable[..., ToolResult]], type[Tool]]:
    """Decorator form: turn a plain function into a Tool class.

    Keeps tool modules free of boilerplate so the spec sits next to the logic.
    """

    def wrap(fn: Callable[..., ToolResult]) -> type[Tool]:
        class _FnTool(Tool):
            spec = ToolSpec(
                name=name,
                version=version,
                description=description,
                params=params,
                returns=returns,
                cost=cost,
                max_tokens_per_call=max_tokens_per_call,
                side_effect=side_effect,
                deterministic=deterministic,
                idempotent=idempotent,
                parallel_safe=parallel_safe,
                timeout_s=timeout_s,
                retries=retries,
                tags=list(tags),
                examples=list(examples),
                impl=f"{fn.__module__}:{fn.__qualname__}",
            )

            def __call__(self, ctx: "RunContext", **kwargs: Any) -> ToolResult:
                return fn(ctx, **kwargs)

        _FnTool.__name__ = f"tool_{name}"
        return _FnTool

    return wrap