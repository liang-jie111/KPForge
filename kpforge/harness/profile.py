"""Profile：把 trace 变成能下判断的表。

先做的是 **零方差指标** —— 不需要任何阈值标定就能信的那一批：

    T1 可达率     每个站点/候选被多大比例的文档真正用到
    T2 分布       重链路实际跑了几个候选、锚点降级到第几级、反思补了几条
    T3 归因       第一个失效环节（一次只归一个）

三条口径必须守住，否则数字会被误读：

1. **可达率取实际工具调用（`tools`），不是 `stages.*.used`**：前者是"真的调了"，
   后者是"配了/记录了"。两者常常不一致。
2. **归因按固定优先级，一次只归一个环节**：归到第一个失效点，后面的不再参与，
   避免一份错例被记成"全是问题"。
3. **不编门槛**：这里只出分布和比例，不判"达标"。判定属于门禁层，
   且必须带 `requirements_source`。
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

# 归因优先级：越靠前越先被判为失效点（与设计里的 parse-first 一致）
ATTRIBUTION_ORDER = ("parse", "chunk", "score", "extract", "reflect", "index")


def _stage_used(item: dict[str, Any], name: str) -> bool:
    return bool(((item.get("stages") or {}).get(name) or {}).get("used"))


# ---------------------------------------------------------------------- T1 --
def reachability(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """T1 可达率：两个口径都给，并显式标出不一致。"""
    total = len(items)
    if not total:
        return {"count": 0}
    by_stage = {name: sum(1 for i in items if _stage_used(i, name)) for name in
                ATTRIBUTION_ORDER}
    by_tool: Counter[str] = Counter()
    for item in items:
        for call in item.get("tools") or []:
            name = str((call or {}).get("tool") or "")
            if name:
                by_tool[name] += 1
    rows = {k: round(v / total, 4) for k, v in by_stage.items()}
    tool_rows = {k: round(v / total, 4) for k, v in by_tool.items()}
    # 口径差异：站点说"用了"但没有任何工具调用
    disagree = [
        {"doc_id": item.get("doc_id"), "stage": name}
        for item in items for name in ATTRIBUTION_ORDER
        if _stage_used(item, name) and not (item.get("tools") or [])
    ]
    return {
        "count": total,
        "by_stage": rows,
        "by_tool": tool_rows,
        "used_without_tool_calls": disagree[:20],
        "note": ("by_tool 是「真的调了」的口径，by_stage 是「记录了」的口径；"
                 "used_without_tool_calls 非空说明有站点自报触发却没留下调用痕迹。"),
    }


# ---------------------------------------------------------------------- T2 --
def distributions(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """T2 分布：全部是计数/比例，零方差。"""
    out: dict[str, Any] = {"count": len(items)}
    if not items:
        return out

    built = [len(((i.get("stages") or {}).get("chunk") or {}).get("candidates") or [])
             for i in items]
    out["candidates_built"] = {
        str(k): v for k, v in sorted(Counter(built).items())}
    out["candidates_built_mean"] = round(sum(built) / len(built), 2)

    # 锚点降级链触发：degrade_level > 0
    levels = [int(((i.get("stages") or {}).get("extract") or {})
                  .get("degrade_level", 0) or 0) for i in items]
    out["degrade_level"] = {str(k): v for k, v in sorted(Counter(levels).items())}
    out["degrade_trigger_rate"] = round(
        sum(1 for x in levels if x > 0) / len(levels), 4)

    # 反思是否真的补了东西
    added = [int(((i.get("stages") or {}).get("reflect") or {}).get("added", 0) or 0)
             for i in items]
    out["reflect_added"] = {str(k): v for k, v in sorted(Counter(added).items())}
    out["reflect_useful_rate"] = round(
        sum(1 for x in added if x > 0) / len(added), 4)

    # 解析路线分布 + c2 形态（超长文档才走 outline_guided）
    routes = [str(((i.get("stages") or {}).get("parse") or {}).get("route") or "?")
              for i in items]
    out["parse_route"] = dict(Counter(routes))
    forms = [str(((i.get("stages") or {}).get("chunk") or {}).get("c2_form") or "-")
             for i in items]
    out["c2_form"] = dict(Counter(forms))
    out["note"] = ("全部是零方差计数：不需要标定任何阈值就能读。")
    return out


# ---------------------------------------------------------------------- T3 --
def attribute_failure(item: dict[str, Any]) -> dict[str, Any]:
    """T3 归因：**一次只归一个环节**，按固定优先级。"""
    for name in ATTRIBUTION_ORDER:
        stage = (item.get("stages") or {}).get(name) or {}
        if not stage.get("used"):
            return {"stage": name, "reason": "not_used",
                    "note": "该站点未触发，链条到此为止"}
        if stage.get("failed") or stage.get("ok") is False:
            return {"stage": name, "reason": str(stage.get("reason") or "failed"),
                    "note": "第一个失效点；后面的环节不再参与归因"}
    return {"stage": None, "reason": "no_failure",
            "note": "全链路站点均未报告失败"}


def attribution_table(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [attribute_failure(i) for i in items]
    counts = Counter(str(r["stage"]) for r in rows)
    return {"by_first_failure": dict(counts),
            "rows": [{"doc_id": i.get("doc_id"), **r} for i, r in zip(items, rows)][:50],
            "note": "一次只归一个环节，避免一份错例被记成「全是问题」。"}


# ------------------------------------------------------------------ publish --
def build_profile(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from .trace import summarize, validate_item

    items = list(items)
    insufficient = [i.get("doc_id") for i in items if validate_item(i)]
    return {
        "trace_summary": summarize(items),
        "T1_reachability": reachability(items),
        "T2_distributions": distributions(items),
        "T3_attribution": attribution_table(items),
        "insufficient_docs": insufficient[:20],
        "usable": not insufficient,
        "note": ("insufficient_docs 非空时，只是**这些文档**的结论不可用；"
                 "其余文档的零方差指标仍然可读。"),
    }