"""把 `Partition` 变成**能直接写进 ES 的 chunk 文档**（`DOC_CHUNKS_MAPPING` 形状）。

只做形状，不做索引：向量先不算（`content_vector` 等三列留空），也不写 ES。
这样"切分结果"能被固化成一个可审计的文件，和打分/索引彻底解耦 ——
切分跑一次，之后调 ChunkScore 不需要再跑模型。

字段来源：`knowledge_system/src/storage/es_store.py::DOC_CHUNKS_MAPPING`。
该映射是 `dynamic: strict`，**多一个字段就会被 ES 拒收**，所以这里:

1. 只允许映射里声明过的字段（`ES_CHUNK_FIELDS`），`validate_chunk_doc()` 强制；
2. 候选名 / K / topic 这些溯源信息没有对应列，只能放进 `tags`（nested + dynamic，
   这是映射里唯一为"结构化标签"留的口子），并且 `type` 标明来源；
3. `line_start/line_end` 用 `content_md` 的行号（1-based 闭区间），不是字节偏移 ——
   映射里就是行号，且行号是给人核对原文用的东西，不要偷换成别的坐标。
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

from ..core.types import ToolErrorCode, fail

# 与 DOC_CHUNKS_MAPPING.properties 一一对应；改这里必须同步 knowledge_system。
ES_CHUNK_FIELDS = {
    "chunk_id", "doc_id", "project_id", "content",
    "content_vector", "question_vector", "answer_vector",
    "line_start", "line_end", "chunk_index",
    "question", "answer", "created_at", "tag", "tags",
}

# 向量列：本阶段**不产生**，只是为了形状完整而出现在文档里的空值。
VECTOR_FIELDS = ("content_vector", "question_vector", "answer_vector")

_LINE_INDEX_CACHE: dict[int, list[int]] = {}


def _line_starts(text: str) -> list[int]:
    key = id(text)
    cached = _LINE_INDEX_CACHE.get(key)
    if cached is not None and len(cached) and cached[-1] <= len(text):
        return cached
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    _LINE_INDEX_CACHE.clear()
    _LINE_INDEX_CACHE[key] = starts
    return starts


def line_of(content_md: str, offset: int) -> int:
    """字符偏移 → 1-based 行号。"""
    import bisect

    starts = _line_starts(content_md)
    pos = bisect.bisect_right(starts, max(0, offset)) - 1
    return max(1, pos + 1)


def validate_chunk_doc(row: dict[str, Any]) -> None:
    """strict 映射守卫：出现未声明字段就**当场失败**，别等 ES 拒收。"""
    extra = {k for k in row if k not in ES_CHUNK_FIELDS}
    if extra:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"chunk doc has fields not declared in DOC_CHUNKS_MAPPING: "
                           f"{sorted(extra)}",
                   detail={"allowed": sorted(ES_CHUNK_FIELDS)})
    missing = {"chunk_id", "doc_id", "content", "chunk_index"} - set(row)
    if missing:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"chunk doc missing required fields: {sorted(missing)}")
    if not isinstance(row["content"], str):
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message="chunk content must be a string")
    for f in VECTOR_FIELDS:
        # 空向量不能是 []：dense_vector 拒绝 0 维。要么没有这个键，要么是 1024 个 float。
        v = row.get(f)
        if v is not None and len(v) != 1024:
            raise fail(code=ToolErrorCode.INVALID_ARGS,
                       message=f"{f} must be absent or 1024-dim, got {len(v)}")


def chunk_id_of(doc_id: str, candidate: str, idx: int) -> str:
    """稳定 ID：同一篇文档 + 同一候选 + 同一序号的 ID 永远一样，重跑不会变。

    这是能"覆写而不是重复插入"的前提 —— 如果用 uuid，每次重切都会在 ES 里堆一份新的。
    """
    return f"{doc_id}__{candidate}__{idx:04d}"


def doc_hash(content_md: str) -> str:
    return hashlib.sha256(content_md.encode("utf-8")).hexdigest()[:16]


def chunk_docs(
    partition: Any,
    doc: Any,
    *,
    project_id: str = "kpforge-local",
    created_at: str | None = None,
    tag: str | None = None,
    include_vectors: bool = False,
    vectors: dict[int, list[float]] | None = None,
) -> list[dict[str, Any]]:
    """`Partition` × `ParsedDocument` → ES chunk 文档列表（无向量、无写入）。"""
    md = doc.content_md
    candidate = getattr(partition, "candidate", "unknown")
    doc_id = getattr(doc, "doc_id", "unknown")
    out: list[dict[str, Any]] = []
    for i, ch in enumerate(partition.chunks):
        row: dict[str, Any] = {
            "chunk_id": chunk_id_of(doc_id, candidate, i),
            "doc_id": doc_id,
            "project_id": project_id,
            "content": ch.text,
            "line_start": line_of(md, ch.start),
            "line_end": line_of(md, ch.end),
            "chunk_index": i,
            "created_at": created_at or "",
            "tag": tag if tag is not None else candidate,
            "tags": _tags_for(ch, candidate, i, doc),
        }
        if include_vectors and vectors is not None:
            v = vectors.get(i)
            if v is not None:
                row["content_vector"] = v
        out.append(row)
    for row in out:
        validate_chunk_doc(row)
    return out


def _tags_for(ch: Any, candidate: str, idx: int, doc: Any) -> list[dict[str, str]]:
    """溯源标签。映射里没有 candidate/topic 列，只能走 `tags`（nested+dynamic）。"""
    tags: list[dict[str, str]] = [
        {"label": candidate, "type": "chunk_candidate"},
        {"label": doc_hash(doc.content_md), "type": "content_hash"},
    ]
    meta = getattr(ch, "meta", None) or {}
    if meta.get("topic"):
        tags.append({"label": str(meta["topic"]), "type": "topic"})
        if meta.get("topic_inherited"):
            tags.append({"label": "inherited", "type": "topic_source"})
        else:
            tags.append({"label": "own_block_start", "type": "topic_source"})
    if meta.get("sub_topics"):
        tags.append({"label": ",".join(map(str, meta["sub_topics"]))[:512],
                     "type": "sub_topics"})
    if getattr(ch, "representation", None):
        tags.append({"label": str(ch.representation), "type": "representation"})
    return tags


def to_ndjson(rows: Iterable[dict[str, Any]]) -> str:
    """ES `_bulk` 的行体（不带 index 头，固化文件里只存文档本身）。"""
    import json

    return "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n"


def shape_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """固化前的体检：字段使用情况、行号单调性、空块。"""
    if not rows:
        return {"rows": 0}
    used: set[str] = set()
    for r in rows:
        used |= set(r)
    problems: list[str] = []
    for i, r in enumerate(rows):
        if not r["content"].strip():
            problems.append(f"chunk {i}: empty content")
        if r["line_end"] < r["line_start"]:
            problems.append(f"chunk {i}: line_end < line_start")
        if r["chunk_index"] != i:
            problems.append(f"chunk {i}: chunk_index mismatch")
    return {
        "rows": len(rows),
        "fields_used": sorted(used),
        "unused_declared_fields": sorted(ES_CHUNK_FIELDS - used),
        "vectors_present": [f for f in VECTOR_FIELDS if f in used],
        "problems": problems,
        "content_chars": sum(len(r["content"]) for r in rows),
    }