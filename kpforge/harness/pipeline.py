"""Harness: stage orchestration, gating, snapshot, resume.

The point of this layer is that a stage is NOT allowed to be a bare function call.
Every stage runs through:
    snapshot(input) -> tool(s) -> gate(s) -> snapshot(output) -> ledger

so that a later failure can be attributed to a stage, a document can be resumed
mid-pipeline, and the token budget stays a hard bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..core.context import RunContext
from ..core.gate import GateChain, GateResult
from ..core.tool import ToolRegistry
from ..core.types import ToolError, ToolErrorCode, ToolFailure


class PipelineAbort(Exception):
    def __init__(self, stage: str, error: ToolError,
                 gate_results: list[GateResult] | None = None) -> None:
        super().__init__(f"stage {stage} aborted: {error}")
        self.stage = stage
        self.error = error
        self.gate_results = gate_results or []


@dataclass
class StageSpec:
    name: str
    run: Callable[[RunContext, dict[str, Any]], dict[str, Any]]
    gates: GateChain | None = None
    optional: bool = False
    # 写进 trace 的站点名（见 harness/trace.STAGE_NAMES）。与 `name` 分开是因为
    # 一个站点可能由多个 stage 组成（例如 chunk 站点下含 c1/c2/c3 三次构建）。
    trace_stage: str = ""


@dataclass
class StageOutcome:
    name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    gates: list[GateResult] = field(default_factory=list)
    error: ToolError | None = None
    resumed: bool = False
    used: bool = True          # "真的跑了**并且产出了东西**"，不是"配了"

UNUSED_KEY = "_stage_unused_reason"   # 站点显式声明"我跑了但没产出"


class Pipeline:
    def __init__(self, ctx: RunContext, registry: ToolRegistry,
                 stages: list[StageSpec]) -> None:
        self.ctx = ctx
        self.registry = registry
        self.stages = stages
        self.outcomes: list[StageOutcome] = []
        # trace 站点名 -> 是否真的跑过
        self._stage_flags: dict[str, bool] = {}

    # -- resume support ---------------------------------------------------- #

    def _resume_marker(self, stage: str) -> Path:
        d = self.ctx.run_dir / "stages"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{stage}.done.json"

    def _is_done(self, stage: str) -> bool:
        return self._resume_marker(stage).exists()

    def _mark_done(self, stage: str, data: dict[str, Any]) -> None:
        import json

        self._resume_marker(stage).write_text(
            json.dumps({"stage": stage, "data": data}, ensure_ascii=False,
                       default=str), encoding="utf-8")

    # -- execution --------------------------------------------------------- #

    def run(self, initial: dict[str, Any], *, resume: bool = False) -> dict[str, Any]:
        state = dict(initial)
        for spec in self.stages:
            if resume and self._is_done(spec.name):
                marker = self._resume_marker(spec.name)
                import json

                data = json.loads(marker.read_text(encoding="utf-8")).get("data", {})
                state.update(data)
                self.outcomes.append(StageOutcome(
                    name=spec.name, ok=True, data=data, resumed=True))
                self.ctx.snapshot.event({"kind": "stage_resumed", "stage": spec.name})
                continue

            self.ctx.snapshot.write(f"stage_in::{spec.name}", {"state_keys": list(state)})
            try:
                out = spec.run(self.ctx, state)
            except ToolFailure as exc:
                if spec.optional:
                    self.ctx.snapshot.event({"kind": "stage_skipped",
                                             "stage": spec.name, "reason": str(exc)})
                    self.outcomes.append(StageOutcome(
                        name=spec.name, ok=False, error=exc.error))
                    continue
                raise PipelineAbort(spec.name, exc) from exc

            gate_results: list[GateResult] = []
            if spec.gates is not None:
                ok, gate_results = spec.gates.run(out)
                self.ctx.snapshot.write(f"stage_gates::{spec.name}",
                                        {"results": [g.model_dump() for g in gate_results]})
                if not ok:
                    failed = [g for g in gate_results if not g.passed and g.blocking]
                    raise PipelineAbort(spec.name, ToolError(
                        code=ToolErrorCode.GATE_FAILED,
                        message=f"gate failed: {failed[0].gate if failed else '?'}",
                        detail={"gates": [g.model_dump() for g in failed]}), gate_results)

            # 站点可以显式声明"跑了但没产出"。不加这条，任何跑完的站点都会被记成
            # used=True，于是"配了=跑了=有产出"三者混为一谈 —— 那正是要防的假阳性。
            unused_reason = None
            if isinstance(out, dict):
                unused_reason = out.pop(UNUSED_KEY, None)
            state.update(out)
            self._stage_flags[spec.trace_stage or spec.name] = (
                False if unused_reason else True)
            if unused_reason:
                self.ctx.snapshot.event({"kind": "stage_unused", "stage": spec.name,
                                         "reason": unused_reason})
            self._mark_done(spec.name, out)
            self.ctx.snapshot.write(f"stage_out::{spec.name}",
                                    {"keys": list(out)})
            self.outcomes.append(StageOutcome(name=spec.name, ok=True,
                                              data=out, gates=gate_results))
        return state

    # -- trace ------------------------------------------------------------- #

    def trace_item(self, *, doc_id: str, source_path: str = "",
                   stages: dict[str, Any] | None = None,
                   meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """组装一条 trace 条目。**没跑的站点也要显式写 used=False**。"""
        from .trace import STAGE_NAMES, new_item

        payload: dict[str, Any] = {}
        for name in STAGE_NAMES:
            flag = self._stage_flags.get(name)
            if flag is None:
                payload[name] = {"used": False, "reason": "stage not in this pipeline"}
            else:
                payload[name] = {"used": bool(flag)}
        for name, fields in (stages or {}).items():
            entry = payload.setdefault(name, {"used": True})
            for key, value in fields.items():
                # `used` 的权威是"这个站点到底跑没跑、有没有产出"，由流水线自己判定。
                # 允许调用方（run_v0 组装 trace 时）覆盖它，就会出现"站点没产出却写
                # used=True"——可达率立刻失真，而且失真方向总是偏高（看起来更完整）。
                if key == "used" and name in self._stage_flags:
                    continue
                entry[key] = value
        # 可达率必须取「真的调了」的口径 —— 从事件日志里读实际工具调用，
        # 而不是从 stage 自报的 used 推。两者常常不一致，这正是要对照的原因。
        tools = self._tool_calls_from_events()
        return new_item(doc_id=doc_id, source_path=source_path, stages=payload,
                        tools=tools, meta=meta)

    def _tool_calls_from_events(self) -> list[dict[str, Any]]:
        import json

        path = self.ctx.run_dir / "events.jsonl"
        if not path.exists():
            return []
        calls: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("kind") != "tool_call":
                continue
            calls.append({"tool": event.get("tool"), "ok": bool(event.get("ok")),
                          "ms": event.get("duration_ms", 0)})
        return calls

    # -- reporting --------------------------------------------------------- #

    def report(self) -> dict[str, Any]:
        return {
            "run_id": self.ctx.run_id,
            "budget": self.ctx.budget.report(),
            "stages": [
                {
                    "stage": o.name, "ok": o.ok, "resumed": o.resumed,
                    "gates": [g.model_dump() for g in o.gates],
                    "error": o.error.model_dump() if o.error else None,
                }
                for o in self.outcomes
            ],
        }