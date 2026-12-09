"""「选定 → 语境化 → 下游」这条线：把链条上的唯一断点补上。

**问题**：`select-partition` 会算出 `selected`，但此前没有任何代码消费它 ——
下游到底该读哪个 `resolved/*.json`，全靠人去翻 `selection.json`。
接抽取层的时候这一步一定会踩，所以先把指针做成机器可读的。

**顺序**（判定属于语境化层，必须跑在选定之后）：

    freeze（规则语境化，0 调用，全候选，供 A/B 对比）
      → score-frozen（ChunkScore + probe）
      → select-partition（gates + 排序）→ selection.json.selected
      → resolve-selected（**只对选中那一个**做判定语境化，S1/S2 才花钱）
      → 下游只读 resolved/selected.json 指向的那一份

为什么不是"判定参与排序"：实测 7 个候选的"需要补信息"块数是 3/3/3/3/4/3/3 ——
区分不开，却要多判 3 个候选；而"块不自足"这件事 probe 健康度已经在量，且更贴近下游。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..core.types import ToolErrorCode, fail
from .context import build_doc_view
from .freeze import load
from .need import Judge
from .resolve import contextualize_partition, verify_resolved

SELECTED_SCHEMA_VERSION = "selected_context.v1"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def selected_key(out_dir: str | Path) -> str:
    """从 `selection.json` 取选中的候选键；取不到就明确报错，别让下游猜。"""
    out = Path(out_dir)
    sel = _read_json(out / "selection.json")
    if not sel:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"{out} 里没有 selection.json；先跑 "
                           f"`select-partition {out} --out {out}/selection.json`",
                   detail={"expected_file": "selection.json"})
    key = str(sel.get("selected") or "")
    if not key:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message="selection.json 没有 selected 字段（status 可能不是 ok）",
                   detail={"status": sel.get("status"),
                           "relaxed_gates": sel.get("relaxed_gates")})
    return key


#: 缺口 → 块头里"回应这个缺口"的行。清单必须能回答"补了什么"，
#: 否则读者只看到"缺外部内容"却不知道块头其实已经指了路。
_INJECTED_BY_CODE = {
    "A": lambda ln: ln.startswith("【本块讲什么】") and "表：" in ln,
    "B": lambda ln: ln.startswith("【本块位置】") or ln.startswith("【上文】"),
    "C": lambda ln: ln.startswith("【外部文档】"),
    "E": lambda ln: ln.startswith("【指代】"),
}


def gaps_of(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    """缺口清单：下游/人只需要看得懂的三件事——哪块、缺什么、补了什么。"""
    out: list[dict[str, Any]] = []
    for c in resolved.get("chunks") or []:
        need = c.get("need") or {}
        if not need.get("needs") and not need.get("weak"):
            continue
        out.append({
            "chunk_id": c.get("chunk_id"),
            "start": c.get("start"), "end": c.get("end"),
            "head": next((ln.strip() for ln in (c.get("text") or "").splitlines()
                          if ln.strip()), "")[:40],
            "needs": list(need.get("needs") or ()),
            "rule_codes": list(need.get("rule_codes") or ()),
            "weak": list(need.get("weak") or ()),
            "source": need.get("source"),
            # 补了什么：块头里回应这些缺口的行（每个码对应的行都会列出来）
            "injected": [ln for ln in (c.get("context_block") or "").splitlines()
                         if any(_INJECTED_BY_CODE[code](ln)
                                for code in (need.get("needs") or ())
                                if code in _INJECTED_BY_CODE)],
        })
    return out


def resolve_selected(out_dir: str | Path, *, key: str | None = None,
                    judge: Judge | None = None) -> dict[str, Any]:
    """只对**选中的那个分区**做语境化，并写出下游唯一入口 `resolved/selected.json`。"""
    out = Path(out_dir)
    target = key or selected_key(out)
    doc, parts, mf = load(out)
    part = parts.get(target)
    if part is None:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"选中键 {target} 不在冻结目录里",
                   detail={"have": sorted(parts)})

    view = build_doc_view(doc)
    resolved = contextualize_partition(doc, part, view, key=target, judge=judge)
    problems = verify_resolved(doc, resolved)
    if problems:
        raise fail(code=ToolErrorCode.INTERNAL,
                   message=f"{target}: 语境化自检失败", detail={"problems": problems[:5]})

    (out / "resolved").mkdir(parents=True, exist_ok=True)
    rf = out / "resolved" / f"{target}.json"
    rf.write_text(json.dumps(resolved, ensure_ascii=False, indent=1), encoding="utf-8")
    sha = hashlib.sha256(rf.read_bytes()).hexdigest()

    gaps = gaps_of(resolved)
    pointer = {
        "schema_version": SELECTED_SCHEMA_VERSION,
        "key": target,
        "file": str(rf.relative_to(out)),
        "sha256": sha,
        "doc_id": doc.doc_id,
        "content_sha256": view.get("content_sha256"),
        "k": resolved["k"],
        "judge": {
            "kind": getattr(judge, "name", "none") if judge is not None else "none",
            # logical = 这块分区"冷跑要几次判定调用"；http = 这一次真发出去几次（缓存命中会少）
            "logical_calls": resolved.get("model_calls", 0),
            "http_calls": int(getattr(judge, "calls", 0) or 0),
            "cache_hits": int(getattr(judge, "cache_hits", 0) or 0),
        },
        "need_source": resolved.get("need_source"),
        "need_stats": {k: v for k, v in (resolved.get("stats") or {}).items()
                       if k.startswith("need") or k.startswith("chunks_need")},
        "gaps": gaps,
    }
    pf = out / "resolved" / "selected.json"
    pf.write_text(json.dumps(pointer, ensure_ascii=False, indent=1), encoding="utf-8")

    # 冻结目录里的条目也指一份，读 manifest 的人不必再翻 resolved/
    for ent in mf.get("partitions") or []:
        if ent.get("key") == target:
            ent["resolved_file"] = pointer["file"]
            ent["resolved_sha256"] = sha
            ent["resolved_stats"] = resolved.get("stats") or {}
            ent["resolved_judged"] = pointer["judge"]["kind"]
            break
    mf["selected_context"] = {k: pointer[k] for k in
                              ("key", "file", "sha256", "k", "judge", "need_stats")}
    mf["selected_context"]["gaps_count"] = len(gaps)
    (out / "manifest.json").write_text(
        json.dumps(mf, ensure_ascii=False, indent=1), encoding="utf-8")
    return pointer


def load_selected_context(out_dir: str | Path) -> dict[str, Any]:
    """下游唯一入口：读回选中的 `resolved`，并校验它没被改过、也对得上 selection.json。"""
    out = Path(out_dir)
    ptr = _read_json(out / "resolved" / "selected.json")
    if not ptr:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"{out} 里没有 resolved/selected.json；先跑 "
                           f"`resolve-selected {out}`",
                   detail={"expected_file": "resolved/selected.json"})
    rf = out / str(ptr["file"])
    if not rf.exists():
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"selected.json 指向的 {ptr['file']} 不存在")
    got = hashlib.sha256(rf.read_bytes()).hexdigest()
    if got != ptr.get("sha256"):
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"{ptr['file']} 在写指针之后被改过（sha256 不符）",
                   detail={"expected": ptr.get("sha256"), "got": got})
    resolved = json.loads(rf.read_text(encoding="utf-8"))
    # 指针必须与 selection.json 一致，否则说明选完又重选过、没重跑语境化
    sel = _read_json(out / "selection.json")
    if sel and sel.get("selected") and sel["selected"] != ptr.get("key"):
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message="selection.json 的 selected 与 selected.json 指针不一致；"
                           "重新跑 resolve-selected",
                   detail={"selection": sel.get("selected"), "pointer": ptr.get("key")})
    return {"pointer": ptr, "resolved": resolved}