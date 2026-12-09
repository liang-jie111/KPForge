"""门禁清单的推导（纯函数，不碰 IO）。

**核心口径**：门槛**不由方案预设**。这是从 ar_agent 的 gates 契约搬过来的最硬的一条：

- 任务给了具体要求（分数、延迟、预算）→ 用任务的数，逐条成为硬门禁；
- 任务没给 → **不编一个门槛**，改走"方案内较好"：以**同一次运行内的基线**
  （KPForge 里就是免费的 `c1_structural`）为标尺，做帕累托选择 + 阶段层不退步。

为什么这么切：绝对门槛需要标定（历史积累或业务约定），项目初期既没有、也没人负责
维护；而"相对基线"这条标尺**每次运行自带**，零外部依赖。

把两者分开之后，`requirements_source` 就成了报告里必须写清的一件事 ——
否则读者看不出"通过"到底是"达标"还是"只是没退步"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 方案内判据的默认值（可被任务要求覆盖，但不作为对外承诺）
BASELINE_CANDIDATE = "c1_structural"
SCHEME_SCORE_TOLERANCE = 0.02       # 相对基线允许的分数退步（绝对值）
SCHEME_COST_RATIO = 1.0             # 相对基线的成本上限倍数
PRIORITIES = ("quality", "balanced", "speed")


@dataclass
class Requirements:
    """任务显式给出的要求。全部为 None = 没给，走方案内相对判据。"""

    chunkscore: float | None = None
    k_max: float | None = None
    max_tokens: float | None = None
    priority: str = "balanced"
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def provided(self) -> bool:
        return bool(self.raw)


def _as_float(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"要求 {name} 需要是数字，收到 {value!r}") from None


def parse_requirements(raw: Any) -> Requirements:
    """把任务给的要求规整成结构。**不认识键就报错**（不静默忽略）。"""
    if raw is None:
        return Requirements()
    if not isinstance(raw, dict):
        raise ValueError("requirements 需要是对象，例如 {chunkscore: 0.7, k_max: 12}")
    allowed = {"chunkscore", "k_max", "max_tokens", "priority"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"requirements 有未知字段 {unknown}；可用：{sorted(allowed)}")
    req = Requirements(raw=dict(raw))
    priority = str(raw.get("priority") or "balanced").lower()
    if priority not in PRIORITIES:
        raise ValueError(f"priority 只能是 {PRIORITIES}，收到 {priority!r}")
    req.priority = priority
    req.chunkscore = _as_float(raw.get("chunkscore"), "chunkscore")
    req.k_max = _as_float(raw.get("k_max"), "k_max")
    req.max_tokens = _as_float(raw.get("max_tokens"), "max_tokens")
    return req


def derive_gate_plan(req: Requirements, *,
                     reference_available: bool = True) -> dict[str, Any]:
    """门禁清单：任务给了的数做硬门禁；没给就走相对基线的方案内判据。"""
    gates: list[dict[str, Any]] = []

    # ---- 任务给定的硬门禁（有就加，没有就不编） ----
    if req.chunkscore is not None:
        gates.append({"id": "G1", "kind": "score", "metric": "chunkscore",
                      "threshold": req.chunkscore, "source": "task",
                      "note": "ChunkScore 达到任务要求（绝对值，需外部标定）"})
    if req.k_max is not None:
        gates.append({"id": "G2", "kind": "structure", "metric": "k",
                      "threshold": req.k_max, "source": "task",
                      "comparison": "<=",
                      "note": "块数不超过任务上限"})
    if req.max_tokens is not None:
        gates.append({"id": "G3", "kind": "cost", "metric": "tokens",
                      "threshold": req.max_tokens, "source": "task",
                      "comparison": "<=", "note": "token 消耗不超过任务上限"})

    # ---- 方案内判据：任何运行都成立，且不需要外部基线 ----
    if reference_available:
        gates.append({
            "id": "G4", "kind": "no_regression", "metric": "chunkscore",
            "tolerance": SCHEME_SCORE_TOLERANCE, "source": "scheme",
            "baseline": BASELINE_CANDIDATE,
            "note": (f"相对同一次运行内的 {BASELINE_CANDIDATE}（免费候选）"
                     f"分数退步不超过 {SCHEME_SCORE_TOLERANCE}；这是「方案内不更差」的定义"),
        })
        gates.append({
            "id": "G5", "kind": "cost_ratio", "metric": "tokens_ratio",
            "threshold": SCHEME_COST_RATIO, "source": "scheme",
            "comparison": "<=", "baseline": BASELINE_CANDIDATE,
            "note": "相对基线候选的成本倍数上限（方案内「更省」的定义）",
        })
    gates.append({
        "id": "G0", "kind": "structural", "source": "scheme",
        "note": ("结构门禁：划分全覆盖、单调不重叠、解析四件套自检通过。"
                 "这条与分数无关，是纯合法性。"),
    })

    objective = {
        "quality": "在通过 G0/G4/G5 的前提下，取分数最高的候选（成本只作记录）",
        "balanced": "在通过 G0/G4/G5 的前提下，取帕累托前沿上「分数-成本」综合最优点",
        "speed": "在通过 G0/G4/G5 的前提下，取成本最低且分数不劣于基线的候选",
    }[req.priority]

    return {
        "requirements_source": "task" if req.provided else "none",
        "priority": req.priority,
        "objective": objective,
        "gates": gates,
        "hard_gate_count": sum(1 for g in gates if g.get("source") == "task"),
        "note": ("任务未给出任何要求：本次只保证「方案内较好」（相对基线不退步且更省），"
                 "报告会标注 requirements_source=none，不得据此声称达到某个绝对水平。"
                 if not req.provided else
                 "任务给出了具体要求：这些要求作为硬门禁，未达即不采纳。"),
    }


# ------------------------------------------------------------------ judging --
def select_candidate(rows: list[dict[str, Any]], plan: dict[str, Any], *,
                     eps: float = 0.03) -> dict[str, Any]:
    """按门禁计划从候选中选一个。**只判，不算新门槛。**

    rows 里每项需含 candidate / chunkscore / tokens / k。
    基线缺失时明确声明"无法做相对判据"，而不是悄悄退回绝对判据。
    """
    if not rows:
        return {"winner": None, "reason": "no_candidates", "gate_results": []}

    base = next((r for r in rows if r["candidate"] == BASELINE_CANDIDATE), None)
    gate_results: list[dict[str, Any]] = []

    # G0 结构门禁：合法性，与分数无关
    struct_ok = [r for r in rows if r.get("structural_ok", True)]
    gate_results.append({"id": "G0", "passed": bool(struct_ok),
                         "source": "scheme",
                         "detail": {"rejected": [r["candidate"] for r in rows
                                                if not r.get("structural_ok", True)]}})
    usable = [r for r in struct_ok if r.get("chunkscore") is not None]
    if not usable:
        return {"winner": None, "reason": "no_scored_candidate",
                "gate_results": gate_results}

    # 任务硬门禁
    for gate in plan["gates"]:
        if gate.get("source") != "task":
            continue
        metric, threshold = gate["metric"], float(gate["threshold"])
        cmp_le = gate.get("comparison") == "<="
        kept, rejected = [], []
        for row in usable:
            value = row.get(metric)
            ok = value is not None and (value <= threshold if cmp_le else value >= threshold)
            (kept if ok else rejected).append(row)
        gate_results.append({"id": gate["id"], "passed": bool(kept),
                             "source": "task", "metric": metric,
                             "threshold": threshold,
                             "detail": {"rejected": [r["candidate"] for r in rejected]}})
        usable = kept
        if not usable:
            return {"winner": None, "reason": f"hard_gate_{gate['id']}_rejected_all",
                    "gate_results": gate_results}

    # 方案内相对判据
    relative_available = base is not None and base.get("chunkscore") is not None
    if relative_available:
        base_score = float(base["chunkscore"])
        greedy, cheaper = [], []
        for row in usable:
            score = float(row["chunkscore"])
            no_regress = score >= base_score - SCHEME_SCORE_TOLERANCE
            tokens = row.get("tokens") or 0
            base_tokens = base.get("tokens") or 0
            cost_ok = (True if not base_tokens
                       else tokens <= base_tokens * SCHEME_COST_RATIO)
            row.update({"_no_regress": no_regress, "_cost_ok": cost_ok})
            if no_regress:
                greedy.append(row)
            if no_regress and cost_ok:
                cheaper.append(row)
        gate_results.append({
            "id": "G4", "passed": bool(greedy), "source": "scheme",
            "baseline": BASELINE_CANDIDATE, "baseline_score": base_score,
            "tolerance": SCHEME_SCORE_TOLERANCE,
            "detail": {"rejected": [r["candidate"] for r in usable
                                   if not r.get("_no_regress")]}})
        gate_results.append({
            "id": "G5", "passed": bool(cheaper), "source": "scheme",
            "detail": {"rejected": [r["candidate"] for r in greedy
                                   if not r.get("_cost_ok")]}})
        pool = cheaper or greedy
    else:
        gate_results.append({
            "id": "G4", "passed": False, "source": "scheme",
            "detail": {"reason": (f"基线候选 {BASELINE_CANDIDATE} 缺失或不可打分为 "
                                  "null —— 无法做相对判据；不得改用绝对门槛冒充通过")}})
        pool = usable

    pool = sorted(pool, key=lambda r: (-float(r["chunkscore"]), r.get("k") or 0,
                                       r["candidate"]))
    top = pool[0]
    tied = [r for r in pool
            if abs(float(r["chunkscore"]) - float(top["chunkscore"])) <= eps]
    if len(tied) > 1 and any(r.get("tokens") for r in tied):
        # ε 以内视为并列，按成本打破（这正是 ε 存在的理由）
        top = min(tied, key=lambda r: (r.get("tokens") or 0,
                                       r.get("k") or 0, r["candidate"]))
    return {
        "winner": top["candidate"],
        "chunkscore": top.get("chunkscore"),
        "tie_broken_within_eps": len(tied) > 1,
        "eps": eps,
        "requirements_source": plan["requirements_source"],
        "gate_results": gate_results,
        "ranking": [r["candidate"] for r in pool],
        "claim_level": ("可声称达到任务要求" if plan["requirements_source"] == "task"
                        else "只可声称「方案内相对基线不更差且更省」，"
                             "不得声称达到任何绝对水平"),
    }