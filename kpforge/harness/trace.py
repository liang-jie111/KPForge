"""Trace 契约：schema、校验、落盘纪律、spill。

trace 是**归因与重放的唯一输入**，所以它的字段集不是随便定的，必须当契约来管：

  * 每个站点必须带 `used: bool` —— 它不表示"这个站点配了"，而表示
    "**这份文档上它真的触发了**"。可达率就是数这个布尔值，**零方差**，
    是标定之前唯一能信的指标。
  * 每个站点声明自己"必须有什么"（`REQUIRED_STAGE_FIELDS`）。缺了字段不是
    警告而是 `insufficient`：**不许拿来下结论**。
  * 落盘纪律：正文可以只留指针，但**分数与排名必须全存**。

为什么归因要用 trace 而不是再跑一遍：重跑会重新引入模型噪声，而 trace 冻结了
"当时到底发生了什么"。这条纪律是从 ar_agent 的 trace/replay 契约搬过来的。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

TRACE_VERSION = 1
MAX_ITEM_BYTES = 64 * 1024

# KPForge 的站点（与设计文档的站点划分一致）
STAGE_NAMES = ("parse", "chunk", "score", "extract", "reflect", "index")

# 每个站点"必须有什么"。`used=False` 时不要求其余字段齐备。
REQUIRED_STAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "parse": ("used", "route", "chars"),
    "chunk": ("used", "candidates", "k_by_candidate"),
    "score": ("used", "scores", "ranking"),
    "extract": ("used", "kp_count", "span_anchor_rejected_rate"),
    "reflect": ("used", "rounds", "added"),
    "index": ("used", "written"),
}


class TraceError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def new_item(*, doc_id: str, source_path: str = "",
             stages: dict[str, Any] | None = None,
             tools: list[dict[str, Any]] | None = None,
             meta: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "doc_id": str(doc_id),
        "source_path": str(source_path),
        "stages": stages or {},
        "tools": tools or [],
        "meta": meta or {},
        "trace_version": TRACE_VERSION,
    }


def validate_item(item: Any) -> list[str]:
    """单条 trace 的问题清单（空 = 合格）。"""
    problems: list[str] = []
    if not isinstance(item, dict):
        return ["trace 条目需要是对象"]
    if not str(item.get("doc_id") or "").strip():
        problems.append("缺少 doc_id")
    if int(item.get("trace_version") or 0) != TRACE_VERSION:
        problems.append(f"trace_version={item.get('trace_version')!r}，"
                        f"本版本要求 {TRACE_VERSION}")

    stages = item.get("stages")
    if not isinstance(stages, dict):
        return problems + ["缺少 stages 对象"]
    for name in STAGE_NAMES:
        stage = stages.get(name)
        if stage is None:
            # 没触发也要显式写 used=False：缺键和"没跑"在报告里必须区分开
            problems.append(f"缺少站点 {name}（没触发请写 'used': false）")
            continue
        if not isinstance(stage, dict):
            problems.append(f"站点 {name} 需要是对象")
            continue
        if not isinstance(stage.get("used"), bool):
            problems.append(f"站点 {name} 缺少布尔字段 used")
        if not stage.get("used"):
            continue
        for field in REQUIRED_STAGE_FIELDS.get(name, ()):
            if field not in stage:
                problems.append(
                    f"站点 {name} 已触发但缺少字段 {field}"
                    f"（缺了就判 insufficient，不许据此下结论）")
    return problems


def is_sufficient(item: Any) -> bool:
    return not validate_item(item)


def summarize(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """只回数字，不回正文 —— 报告要能一眼看结论。"""
    rows = list(items)
    if not rows:
        return {"count": 0}
    bad = [i for i, r in enumerate(rows) if validate_item(r)]
    stage_hits = {name: 0 for name in STAGE_NAMES}
    tool_calls = 0
    for r in rows:
        for name in STAGE_NAMES:
            if ((r.get("stages") or {}).get(name) or {}).get("used"):
                stage_hits[name] += 1
        tool_calls += len(r.get("tools") or [])
    return {
        "count": len(rows),
        "insufficient_count": len(bad),
        "insufficient_indices": bad[:20],
        "stage_activation_rate": {
            name: round(hits / len(rows), 4) for name, hits in stage_hits.items()},
        "avg_tool_calls": round(tool_calls / len(rows), 2),
        "note": ("stage_activation_rate 数的是 used 布尔值，零方差，"
                 "不需要任何阈值标定就能信；insufficient_count 非 0 时其它结论不可用。"),
    }


# ------------------------------------------------------------------ storage --
class TraceStore:
    """按条目落盘 + spill。超限不截断（截断出来的 trace 不能用于归因）。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "trace.jsonl"
        self.spill_dir = self.root / "spill"

    def append(self, item: dict[str, Any]) -> dict[str, Any]:
        problems = validate_item(item)
        payload = json.dumps(item, ensure_ascii=False, default=str)
        size = len(payload.encode("utf-8"))
        stored = dict(item)
        if size > MAX_ITEM_BYTES:
            # spill：正文挪到旁路文件，条目里只留指针 + 全部分数
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            doc_id = str(item.get("doc_id") or "item")
            spill = self.spill_dir / f"{doc_id}.json"
            spill.write_text(payload, encoding="utf-8")
            stored = {
                "doc_id": item.get("doc_id"),
                "source_path": item.get("source_path"),
                "stages": item.get("stages"),
                "tools": item.get("tools") or [],
                "meta": {**(item.get("meta") or {}),
                         "spilled": True, "spill_path": str(spill),
                         "bytes": size},
                "trace_version": TRACE_VERSION,
            }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(stored, ensure_ascii=False, default=str) + "\n")
        return {"problems": problems, "insufficient": bool(problems),
                "spilled": stored.get("meta", {}).get("spilled", False)}

    def load(self, *, strict: bool = False) -> list[dict[str, Any]]:
        """坏行默认跳过并计数；strict=True 时直接报错（不静默吞掉）。"""
        items: list[dict[str, Any]] = []
        if not self.path.exists():
            return items
        bad_lines = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                bad_lines += 1
                if strict:
                    raise TraceError("BAD_LINE", f"trace 有 {bad_lines} 行无法解析")
        if bad_lines and not strict:
            self.path.with_suffix(".badlines").write_text(str(bad_lines), encoding="utf-8")
        return items

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)