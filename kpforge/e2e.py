"""端到端：一份文档 → 解析/切分（服务内核）→ 逐块抽取 → JSONL（ES `atoms` 结构）。

为什么单独一个模块而不是塞进 `cli.py`：
  * CLI 只负责参数解析与打印，**产出物必须能被测试直接 import 断言**；
  * 这条链路是"能用真文档跑出东西"的最小闭环，后面加存储（写 ES）/反思 agent/
    批量目录都挂在这里，而不是在命令行里长出来。

阶段口径（与 KS 集成一一对应）：
  `parse` + `chunk` 是**同一次 `/v1/chunk` 调用**（服务内核既解析又切分，分不开也不必分开），
  `extract` 才是每块一次模型调用。所以 `--stages` 只决定**要不要往下走**，不改变前两步。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from .extract.referee import to_es_atom
from .extract.reflect import reflect_chunk
from .extract.runner import extract_chunk

STAGES = ("parse", "chunk", "extract")


def _normalize_stages(stages: str | Iterable[str] | None) -> list[str]:
    if stages is None:
        return ["parse", "chunk"]
    items = ([s.strip() for s in stages.split(",")] if isinstance(stages, str)
             else [str(s).strip() for s in stages])
    items = [s for s in items if s]
    bad = [s for s in items if s not in STAGES]
    if bad:
        raise ValueError(f"未知阶段 {bad}；可用：{', '.join(STAGES)}")
    return items


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def run_document(path: str | Path, *, stages: str | Iterable[str] | None = None,
                 out_dir: str | Path | None = None,
                 project_id: str = "kpforge-local", doc_id: str = "",
                 doc_title: str = "", image_text: bool = True,
                 token_limit: int = 3000, route: str = "auto", k_target: int = 1,
                 chunk_limit: int = 0,
                 extract_backend: str = "", max_tokens: int = 8192,
                 cache_path: str | Path | None = None,
                 reflect: bool = False, reflect_turns: int = 5,
                 reflect_tools: int = 10, reflect_when: str = "gap",
                 reflect_trace: str | Path | None = None,
                 ctx: Any = None) -> dict[str, Any]:
    """跑一份文档。返回**可直接 boss 打印也可直接断言**的结构化报告。

    `ctx` 可注入（测试用 FakeLLM）；不给就按 `Config` 构造真实后端。
    """
    from .service.chunker import chunk_request

    path = Path(path)
    stage_list = _normalize_stages(stages)
    started = time.time()

    body = chunk_request(filename=path.name, data=path.read_bytes(),
                        image_text=bool(image_text), token_limit=int(token_limit),
                        route=route, k_target=int(k_target),
                        doc_id=(doc_id or None), project_id=project_id,
                        doc_title=(doc_title or ""))
    chunks = body.get("chunks") or []
    if chunk_limit:
        chunks = chunks[: int(chunk_limit)]
    doc_view = (body.get("parse_meta") or {}).get("doc_view") or {}
    base = str((doc_view.get("title") or path.name))

    report: dict[str, Any] = {
        "path": str(path), "doc_id": body.get("doc_id") or doc_id or base,
        "stages": stage_list,
        "parse": {"doc_type": body.get("doc_type"), "input_kind": body.get("input_kind"),
                  "md_lines": (body.get("md") or {}).get("lines"),
                  "md_chars": (body.get("md") or {}).get("chars"),
                  "outline": len(body.get("outline") or [])},
        "chunk": {"k": (body.get("selection") or {}).get("k"), "chunks": len(chunks),
                  "bytes": len(json.dumps(body, ensure_ascii=False))},
        "extract": {},
    }

    atoms: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    if "extract" in stage_list and chunks:
        if ctx is None:
            ctx = _default_ctx(path)
        per_chunk: list[dict[str, Any]] = []
        cost_total: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        for chunk in chunks:
            got = extract_chunk(ctx, chunk, doc_view=doc_view,
                                endpoint=extract_backend,
                                max_tokens=int(max_tokens),
                                cache_path=cache_path)
            cid = str(chunk.get("chunk_id") or chunk.get("chunk_index"))
            for item in got.get("dropped") or []:
                dropped.append(dict(item, chunk_id=cid))
            if not got.get("ok"):
                per_chunk.append({"chunk_id": cid, "ok": False,
                                  "error": got.get("error")})
                continue
            cost = got.get("cost") or {}
            for key in cost_total:
                cost_total[key] += int(cost.get(key) or 0)
            tags = chunk.get("tags") or []
            path_label = next((t["label"] for t in tags
                               if str(t.get("type")) == "path"), "")
            entry: dict[str, Any] = {
                "chunk_id": cid, "ok": True, "atoms": len(got["atoms"]),
                "dropped": len(got.get("dropped") or []),
                "truncated": bool(got.get("truncated")),
                "cache_hit": bool(got.get("cache_hit")),
                "completion_tokens": int(cost.get("completion_tokens") or 0)}
            if reflect and got["atoms"] and _should_reflect(
                    reflect_when, entry, chunk, got["atoms"]):
                rget = reflect_chunk(ctx, chunk, got["atoms"], doc_view=doc_view,
                                     max_turns=int(reflect_turns),
                                     max_tool_calls=int(reflect_tools),
                                     endpoint=extract_backend,
                                     trace_path=reflect_trace)
                got = dict(got, atoms=rget["atoms"])
                entry.update({
                    "atoms": len(got["atoms"]),
                    "reflected": True, "reflect_added": rget["added"],
                    "reflect_edited": rget["edited"],
                    "reflect_merged": rget["merged"],
                    "reflect_excluded": rget["excluded"],
                    "reflect_turns": rget["turns"],
                    "reflect_stop": rget["stop_reason"],
                    "reflect_growth_ceiling": rget["growth_ceiling"]})
                for key in cost_total:
                    cost_total[key] += int((rget.get("cost") or {}).get(key) or 0)
            for kp in got["atoms"]:
                atoms.append(to_es_atom(
                    kp, doc_id=report["doc_id"], project_id=project_id,
                    chunk_id=cid, tags=tags,
                    tag=_doc_scope_label(tags), path=path_label))
            per_chunk.append(entry)
        report["extract"] = {
            "backend": (extract_backend or "config"),
            "atoms": len(atoms), "dropped": len(dropped),
            "dropped_by_reason": _count(dropped, "reason"),
            "by_modality": _count(atoms, "modality"),
            "cost": cost_total,
            "cache_hits": sum(1 for c in per_chunk if c.get("cache_hit")),
            "truncated_chunks": sum(1 for c in per_chunk if c.get("truncated")),
            "failed_chunks": [c for c in per_chunk if not c.get("ok")],
            "reflected_chunks": sum(1 for c in per_chunk if c.get("reflected")),
            "reflect_skipped": sum(1 for c in per_chunk
                                   if reflect and not c.get("reflected") and c.get("ok")),
            "reflect_added": sum(int(c.get("reflect_added") or 0) for c in per_chunk),
            "per_chunk": per_chunk,
        }

    report["elapsed_ms"] = int((time.time() - started) * 1000)
    if out_dir:
        out = Path(out_dir) / (report["doc_id"] or "doc")
        out.mkdir(parents=True, exist_ok=True)
        if "extract" in stage_list:
            atoms_path = out / "atoms.jsonl"
            report["outputs"] = {"atoms_path": str(atoms_path),
                                 "atoms_rows": _write_jsonl(atoms_path, atoms)}
        if (body.get("md") or {}).get("content"):
            md_path = out / "parse.md"
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(body["md"]["content"], encoding="utf-8")
            report.setdefault("outputs", {})["parse_md"] = str(md_path)
        chunk_path = out / "chunks.json"
        chunk_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=1),
                              encoding="utf-8")
        report.setdefault("outputs", {})["chunks_json"] = str(chunk_path)
        report_path = out / "run.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        report.setdefault("outputs", {})["run_json"] = str(report_path)
    return report


def _should_reflect(when: str, entry: dict[str, Any], chunk: dict[str, Any],
                    atoms: list[dict[str, Any]]) -> bool:
    """反思要不要上场。**默认 `gap`**：实测（见 docs）首轮干净时"每块都反思"补不出东西，
    一份 8 块文档白烧 ~63k prompt tokens、补充 0 条 —— 所以按确定性信号收窄。

    * `imperfect`：只有"首轮不干净"（有拒收/截断）的块才反思
    * `gap`：只有规则枚举出候选缺口（未引用 + 有元素信号）的块才反思
    """
    mode = (when or "always").strip().lower()
    if mode == "imperfect":
        return bool(entry.get("dropped") or entry.get("truncated"))
    if mode == "gap":
        from .extract.reflect import ReflectSession

        sess = ReflectSession(chunk=chunk, atoms=list(atoms), base_count=len(atoms))
        return bool(sess.candidate_gaps())
    return True


def _doc_scope_label(tags: list[dict[str, Any]]) -> str:
    for item in tags:
        if str(item.get("type")) == "doc_scope":
            return str(item.get("label") or "")
    return ""


def _count(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        name = str(row.get(key) or "?")
        out[name] = out.get(name, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _default_ctx(path: Path) -> Any:
    """不注入 ctx 时：真实 `LLMClient` + `DEFAULT_CONFIG`（抽取默认走 Bedrock）。"""
    from .config import DEFAULT_CONFIG
    from .llm.client import LLMClient

    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.config = DEFAULT_CONFIG          # 注意：`LLMClient` 要的是同一个 Config 实例
    ctx.llm = LLMClient(DEFAULT_CONFIG)
    ctx.run_dir = path.with_suffix("")
    return ctx