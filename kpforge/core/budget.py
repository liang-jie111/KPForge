"""Token/cost ledger with a hard kill switch.

Every tool call goes through the registry, so every call is accounted here. The
budget is what makes an agent loop safe: without it a reflection step can burn an
unbounded number of turns.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .types import Cost, ToolError, ToolErrorCode


class BudgetExceeded(Exception):
    def __init__(self, error: ToolError):
        super().__init__(str(error))
        self.error = error


class Budget:
    """Per-document budget, split by scope (tool name or stage name).

    `limits` maps scope -> max total tokens; `None` means unlimited for that scope.
    A `global_limit` applies on top. Exceeding raises `BudgetExceeded` before the
    money is spent, which is the only reliable way to bound an agent loop.
    """

    def __init__(
        self,
        global_limit: int | None = None,
        limits: dict[str, int] | None = None,
    ) -> None:
        self.global_limit = global_limit
        self.limits = dict(limits or {})
        self._spent: dict[str, int] = defaultdict(int)
        self._cost: dict[str, Cost] = defaultdict(Cost)
        self._total = 0

    # -- checks ------------------------------------------------------------ #

    def check(self, scope: str, projected_tokens: int = 0) -> None:
        limit = self.limits.get(scope)
        if limit is not None and self._spent[scope] + projected_tokens > limit:
            raise BudgetExceeded(ToolError(
                code=ToolErrorCode.BUDGET_EXCEEDED,
                message=f"scope {scope!r} budget exhausted",
                detail={"scope": scope, "limit": limit,
                        "spent": self._spent[scope],
                        "projected": projected_tokens},
            ))
        if (self.global_limit is not None
                and self._total + projected_tokens > self.global_limit):
            raise BudgetExceeded(ToolError(
                code=ToolErrorCode.BUDGET_EXCEEDED,
                message="global budget exhausted",
                detail={"limit": self.global_limit, "spent": self._total,
                        "projected": projected_tokens},
            ))

    # -- accounting -------------------------------------------------------- #

    def charge(self, scope: str, cost: Cost) -> None:
        self._spent[scope] += cost.total_tokens
        self._cost[scope] = self._cost[scope] + cost
        self._total += cost.total_tokens

    # -- reporting --------------------------------------------------------- #

    def spent(self, scope: str) -> int:
        return self._spent[scope]

    @property
    def total(self) -> int:
        return self._total

    def report(self) -> dict[str, Any]:
        return {
            "total_tokens": self._total,
            "global_limit": self.global_limit,
            "by_scope": {
                scope: {
                    "tokens": self._spent[scope],
                    "calls": self._cost[scope].calls,
                    "limit": self.limits.get(scope),
                }
                for scope in self._spent
            },
        }