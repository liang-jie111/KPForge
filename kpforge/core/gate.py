"""Gates: the single place where "is this good enough to continue?" is decided.

Kept deliberately dumb and inspectable — a gate reads a result and returns a
verdict with numbers. No gate may call a model, otherwise the gate itself becomes
an unmeasurable source of variance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from pydantic import BaseModel, Field


class GateResult(BaseModel):
    gate: str
    passed: bool
    score: float | None = None
    threshold: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    # "record" gates observe only and never block during calibration
    blocking: bool = True


def _pick(data: dict[str, Any], *paths: str) -> Any:
    """Read a field from a stage output, allowing nested "a.b" paths.

    Stage outputs are shaped by whoever wrote the stage; a gate should not break
    just because a value sits one level deeper.
    """
    for path in paths:
        cur: Any = data
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if cur is not None:
            return cur
    return None


class Gate(ABC):
    name: str

    @abstractmethod
    def evaluate(self, data: dict[str, Any]) -> GateResult:  # pragma: no cover
        ...


class GateChain:
    """Runs gates in order; a failing blocking gate aborts the chain."""

    def __init__(self, gates: Sequence[Gate]) -> None:
        self.gates = list(gates)

    def run(self, data: dict[str, Any]) -> tuple[bool, list[GateResult]]:
        results: list[GateResult] = []
        ok = True
        for gate in self.gates:
            try:
                res = gate.evaluate(data)
            except Exception as exc:  # a crashing gate must not crash the run
                res = GateResult(gate=gate.name, passed=False,
                                 detail={"exception": repr(exc)}, blocking=True)
            results.append(res)
            if not res.passed and res.blocking:
                ok = False
                break
        return ok, results


# --------------------------------------------------------------------------- #
# Concrete gates used by the skeleton
# --------------------------------------------------------------------------- #


class NonEmptyTextGate(Gate):
    """Parsing gate: a document that produced almost no text is a parse failure,
    not an empty document. Catches the "wrong model / text-only endpoint" trap."""

    name = "non_empty_text"

    def __init__(self, min_chars: int = 32) -> None:
        self.min_chars = min_chars

    def evaluate(self, data: dict[str, Any]) -> GateResult:
        content = _pick(data, "content_md", "document.content_md") or ""
        n = len(content)
        return GateResult(
            gate=self.name,
            passed=n >= self.min_chars,
            score=float(n),
            threshold=float(self.min_chars),
            detail={"chars": n},
        )


class MinChunkCountGate(Gate):
    """Chunking gate: at least 1 chunk must exist; records K for bias checks."""

    name = "min_chunk_count"

    def __init__(self, min_k: int = 1) -> None:
        self.min_k = min_k

    def evaluate(self, data: dict[str, Any]) -> GateResult:
        # 站点输出的键名是 partition_c1 / partition_c2 / partition_c3 …；
        # 只列死分区名会让"新加一个候选"变成门静默读 0（看起来像候选为空）。
        chunks = _pick(data, "chunks", "partition.chunks", "partition_c1.chunks",
                       "partition_c2.chunks", "partition_c3.chunks") or []
        k = len(chunks)
        return GateResult(gate=self.name, passed=k >= self.min_k,
                          score=float(k), threshold=float(self.min_k),
                          detail={"k": k})


class RecordOnlyGate(Gate):
    """Wraps a gate and downgrades it to observation during calibration."""

    def __init__(self, inner: Gate) -> None:
        self.inner = inner
        self.name = f"record::{inner.name}"

    def evaluate(self, data: dict[str, Any]) -> GateResult:
        res = self.inner.evaluate(data)
        res.blocking = False
        res.gate = self.name
        return res