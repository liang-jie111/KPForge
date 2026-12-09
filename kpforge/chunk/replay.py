"""反事实重放：冻结上游、只换参数，毫秒级重算 ChunkScore。

成立的前提只有一句：**分量全落盘**（见 chunk/score.py）。于是

    已冻结的分量  +  变体参数  →  这一组参数的边际影响

不跑模型、不碰文档，所以原本"改一个权重就要重跑一遍 LI 前向"的标定，
变成一张可扫的表。设计里那批未定阈值（w_li/w_sd、tau_li、N、tau_sim）
就是靠这个离线标定的。

有一条自检必须过，否则整套东西都是假的：

    `original` 变体的重放结果必须与落盘时记录的分数**逐候选一致**。
    不一致说明重放实现有 bug（读错字段、口径漂移），此时任何消融结论都不成立。

这条纪律是从 ar_agent 的 replay/identity_check 直接搬过来的 —— 它是"能下结论"
和"自以为能下结论"之间的分界线。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .score import PartitionComponents, k_bias, score_from_components

IDENTITY_TOLERANCE = 1e-9


class ReplayError(Exception):
    pass


@dataclass
class Variant:
    name: str
    params: dict[str, Any]


def replay_one(comp: PartitionComponents, params: dict[str, Any]) -> dict[str, Any]:
    """用一组参数重算单个候选 —— 走的是与落盘时**同一个**打分函数。"""
    return score_from_components(comp, params)


def identity_check(comps: Sequence[PartitionComponents]) -> dict[str, Any]:
    """用落盘时记录的参数重放，必须与记录的 chunkscore 逐候选一致。"""
    rows = []
    ok_all = True
    for comp in comps:
        stored = (comp.recorded_score if comp.recorded_score is not None
                  else comp.chunk_score())
        again = replay_one(comp, comp.params)["chunkscore"]
        if stored is None and again is None:
            agree = True
        elif stored is None or again is None:
            agree = False
        else:
            agree = abs(stored - again) <= max(IDENTITY_TOLERANCE, 1e-6 * abs(stored))
        ok_all = ok_all and agree
        rows.append({"candidate": comp.candidate, "stored": stored,
                     "replayed": again, "agree": agree})
    return {"passed": ok_all, "rows": rows,
            "note": ("不通过说明重放实现与落盘口径不一致，"
                     "此时下面任何变体的 delta 都不可用。")}


def sweep(comps: Sequence[PartitionComponents], variants: Iterable[Variant]) -> dict[str, Any]:
    """扫参数：每个变体给出每个候选的重算结果 + 相对 original 的变化。"""
    identity = identity_check(comps)
    base_rows = {c.candidate: replay_one(c, c.params) for c in comps}
    rows = []
    for variant in variants:
        per = {}
        for comp in comps:
            got = replay_one(comp, {**comp.params, **variant.params})
            base = base_rows[comp.candidate]
            delta = (None if got["chunkscore"] is None or base["chunkscore"] is None
                     else round(got["chunkscore"] - base["chunkscore"], 6))
            per[comp.candidate] = {**got, "delta": delta}
        ranked = sorted(
            (name for name, r in per.items() if r["chunkscore"] is not None),
            key=lambda name: (-per[name]["chunkscore"], per[name]["k"], name))
        rows.append({"variant": variant.name, "params": variant.params,
                     "per_candidate": per, "winner": ranked[0] if ranked else None,
                     "ranking": ranked})
    # 每个变体自身的块数偏置也要看：权重一动，可能只是在奖励更多块
    bias = {}
    for row in rows:
        pts = [{"k": r["k"], "chunkscore": r["chunkscore"]}
               for r in row["per_candidate"].values()]
        bias[row["variant"]] = k_bias(pts)
    return {
        "identity_check": identity,
        "baseline": base_rows,
        "variants": rows,
        "bias_by_variant": bias,
        "usable": identity["passed"],
        "note": ("identity_check 不通过时，这些 delta 一律不可用。"
                 "bias_by_variant 用来看某一组权重是否只是在奖励块数多。"),
    }