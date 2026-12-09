"""固化切分结果：跑一次切分，之后只读文件调 ChunkScore。

**为什么必须固化**：`c2`/`c3` 是采样的（temperature 0.1）。不固化的话，每调一次分数
就要重跑一次切分，而切分结果本身会变 —— 于是"分数变好了"永远分不清是**打分改动**
带来的还是**切分抖动**带来的。这是标定最忌讳的事，之前已经吃过一次亏（两次实跑 c3
的 K 是 17 和 16，分数排序都跟着变了）。

固化产物（一个目录，全部是纯文本，可 diff、可进版本库）：

```
<dir>/
  manifest.json            文档指纹 + 候选清单 + 每份文件的 sha256 + 时间
  document.json            doc.to_delivery()（含 content_md 与 span_map）
  <原文件名>.md            正文本身（= document.json 的 content_md，逐字，UTF-8）
  partitions/<cand>.json   Partition.to_dict()
  es/<cand>.ndjson         DOC_CHUNKS_MAPPING 形状的 chunk 文档（无向量）
```

读回来时做**完整性校验**：sha256 不符 / K 与 manifest 不符 → 直接失败。宁可报错，
也不要拿一份悄悄被改过的文件和别的运行结果比较。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from ..core.types import ToolErrorCode, fail
from ..parse.base import ParsedDocument
from .structural import Partition
from ..index.es_doc import chunk_docs, shape_report, to_ndjson

SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_coverage(doc: ParsedDocument, part: Partition) -> None:
    """分区块必须**连续覆盖**全文：既不许重叠，也不许留缝。

    实测事故：`_split_oversize` 后处理误把每个 span 都判成"空白碎片"，于是
    「四、参考话术」整块从分区里凭空消失 —— K 少 1、没有报错、所有分数照常算。
    这种"静默少一块知识"必须在落盘时断掉，不能等到人肉比对才发现。
    """
    total = doc.char_count
    if not part.chunks:
        raise ValueError(f"{part.candidate}: empty partition")
    if part.chunks[0].start != 0:
        raise ValueError(f"{part.candidate}: partition does not start at 0")
    if part.chunks[-1].end != total:
        raise ValueError(f"{part.candidate}: ends at {part.chunks[-1].end}, "
                         f"document has {total} chars")
    for cur in part.chunks:
        if cur.end <= cur.start:
            raise ValueError(f"{part.candidate}: zero-length chunk at {cur.start}")
    for prev, cur in zip(part.chunks, part.chunks[1:]):
        if cur.start != prev.end:
            raise ValueError(f"{part.candidate}: gap/overlap between {prev.end} "
                             f"and {cur.start}")


def key_of(part: Any) -> str:
    """固化键 = `候选名@T_max`。

    只按候选名写文件会**静默覆盖**：c1 的 5 个档位全叫 `c1_structural`，
    实测 5 份固化成 1 份，K 只剩最后一档的 2。`commit(名字)` 相同即视为同一个东西，
    这是文件系统最容易骗人的地方，所以键必须把 T_max 带上。
    """
    name = getattr(part, "candidate", None) or part.get("candidate", "unknown")
    tl = getattr(part, "token_limit", None)
    if tl is None:
        tl = (part.get("token_limit") if isinstance(part, dict) else None)
    return f"{name}@{tl}" if tl else str(name)


def _safe_name(candidate: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_@") else "_" for c in candidate)


# 文件名里不能出现的字符（Windows 那边也要能打开：冻结目录经常被拷来拷去）。
_BAD_NAME_CHARS = set('/\\:*?"<>|\0\n\r\t')


def content_file_name(doc: ParsedDocument) -> str:
    """正文派生视图的文件名：**原文件名 + `.md`**。

    为什么不叫统一的 `content.md`：一个目录里放好几篇文档时（批量标定、语料清单），
    `content.md` 谁是谁完全看不出来。用原文件名，`ls` 一眼就知道这是哪篇正文，
    也方便直接和源文件对照（`diff` 一看就知道解析吃了多少字）。
    """
    stem = ""
    if getattr(doc, "source_path", ""):
        stem = Path(str(doc.source_path).replace("\\", "/")).stem
    stem = (stem or getattr(doc, "doc_id", "") or "").strip()
    stem = "".join("_" if c in _BAD_NAME_CHARS else c for c in stem).strip(". ")
    return f"{stem or 'document'}.md"


def freeze(
    out_dir: str | Path,
    doc: ParsedDocument,
    partitions: Iterable[Partition],
    *,
    project_id: str = "kpforge-local",
    note: str = "",
    vectors: dict[str, dict[int, list[float]]] | None = None,
    telemetry: dict[str, dict[str, Any]] | None = None,
    failures: list[dict[str, Any]] | None = None,
    with_context: bool = True,
) -> dict[str, Any]:
    """写出一套可复跑的切分快照，返回 manifest。

    `with_context=True` 时额外产出**语境化产物**（`doc_view.json` +
    `resolved/<候选>.json`）：下游抽取只读 `resolved`，块已经自带面包屑、背景块与
    就地标注的指代。这一层**零模型调用**，所以默认开着——不做反而要在抽取阶段重做。
    """
    out = Path(out_dir)
    (out / "partitions").mkdir(parents=True, exist_ok=True)
    (out / "es").mkdir(parents=True, exist_ok=True)

    doc_view: dict[str, Any] | None = None
    if with_context:
        from .context import build_doc_view

        doc_view = build_doc_view(doc)
        vf = out / "doc_view.json"
        vf.write_text(json.dumps(doc_view, ensure_ascii=False, indent=1,
                                 sort_keys=True), encoding="utf-8")

    doc_file = out / "document.json"
    doc_file.write_text(
        json.dumps(doc.to_delivery(), ensure_ascii=False, indent=1, sort_keys=True),
        encoding="utf-8")

    # **正文也要有一份能直接读的文件**：`document.json` 里 content_md 是转义过的
    # 单行 JSON 字符串，人没法 diff、没法用编辑器看第 N 个字、也没法把 offset 拿去
    # 对照。这个 `<原文件名>.md` 是同一份文字的**逐字副本**（UTF-8，不加任何头注释
    # —— 加了就不再是"逐字"，`content_md[start:end]` 这类偏移校验会立刻失效）。
    content_file = out / content_file_name(doc)
    content_file.write_bytes(doc.content_md.encode("utf-8"))

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for part in partitions:
        # 工具层返回的是 dict（`Partition.to_dict()`），脚本里传的是对象。
        # 两种都收，否则"从工具直接固化"和"从脚本固化"会走出两条不同的路径。
        if isinstance(part, dict):
            part = Partition.from_dict(part)
        _check_coverage(doc, part)
        cand = _safe_name(key_of(part))
        if cand in seen:
            raise fail(code=ToolErrorCode.INVALID_ARGS,
                       message=f"duplicate frozen key {cand!r}: two candidates would "
                               f"overwrite each other's file")
        seen.add(cand)
        pf = out / "partitions" / f"{cand}.json"
        pf.write_text(json.dumps(part.to_dict(), ensure_ascii=False, indent=1),
                      encoding="utf-8")
        rows = chunk_docs(part, doc, project_id=project_id,
                          vectors=(vectors or {}).get(cand))
        ef = out / "es" / f"{cand}.ndjson"
        ef.write_text(to_ndjson(rows), encoding="utf-8")
        resolved_meta: dict[str, Any] = {}
        if doc_view is not None:
            from .resolve import contextualize_partition, verify_resolved

            resolved = contextualize_partition(doc, part, doc_view, key=cand)
            problems = verify_resolved(doc, resolved)
            if problems:
                raise fail(code=ToolErrorCode.GATE_FAILED,
                           message=f"resolved partition failed self-check: {problems[:3]}",
                           detail={"candidate": cand, "problems": problems[:10]})
            (out / "resolved").mkdir(parents=True, exist_ok=True)
            rf = out / "resolved" / f"{cand}.json"
            rf.write_text(json.dumps(resolved, ensure_ascii=False, indent=1),
                          encoding="utf-8")
            resolved_meta = {
                "resolved_file": str(rf.relative_to(out)),
                "resolved_sha256": _sha256(rf),
                "resolved_stats": resolved.get("stats") or {},
            }
        entries.append({
            **resolved_meta,
            "key": cand,
            "candidate": getattr(part, "candidate", "unknown"),
            "k": len(part.chunks),
            "representation": getattr(part, "representation", ""),
            "token_limit": getattr(part, "token_limit", None),
            "partition_file": str(pf.relative_to(out)),
            "partition_sha256": _sha256(pf),
            "es_file": str(ef.relative_to(out)),
            "es_sha256": _sha256(ef),
            "es_rows": len(rows),
            "chunk_chars": [len(c.text) for c in part.chunks],
            "shape": shape_report(rows),
            "telemetry": (telemetry or {}).get(cand) or _telemetry_of(part),
        })

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": note,
        "project_id": project_id,
        "document": {
            "doc_id": doc.doc_id,
            "source_path": doc.source_path,
            "doc_type": doc.doc_type,
            "content_chars": len(doc.content_md),
            "content_sha256": hashlib.sha256(
                doc.content_md.encode("utf-8")).hexdigest(),
            "file": "document.json",
            "file_sha256": _sha256(doc_file),
            "content_file": content_file.name,
            "content_file_sha256": _sha256(content_file),
            "parse_meta": doc.parse_meta,
            "blocks": [
                {"kind": b.kind, "start": b.start, "end": b.end,
                 "level": getattr(b, "level", 0)}
                for b in doc.blocks
            ],
        },
        "partitions": entries,
        "doc_view": ({
            "file": "doc_view.json",
            "file_sha256": _sha256(out / "doc_view.json"),
            "schema_version": doc_view.get("schema_version"),
            "stats": doc_view.get("stats"),
        } if doc_view is not None else None),
        # **失败的候选必须留痕**：否则读固化文件的人会以为"没这个候选"就是"没跑过"。
        # c2 的锚点解析失败是采样相关的真实结果，不能因为"重跑成功了"就当它没发生。
        "failures": list(failures or []),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def _telemetry_of(part: Partition) -> dict[str, Any]:
    tel = getattr(part, "meta", None) or {}
    return {k: tel[k] for k in ("c2_telemetry", "c3_telemetry") if k in tel} or \
        {k: v for k, v in tel.items() if k.endswith("_telemetry")}


def _ensure_content_md(out: Path, doc: ParsedDocument,
                       manifest: dict[str, Any]) -> dict[str, Any]:
    """保证正文派生视图存在且与 `document.json` 的 content_md **逐字一致**。

    权威源永远是 `document.json`（它带 sha256 校验），派生视图是给人看的副本：
    缺了就补，被人改过就按权威源覆盖（不报错 —— 派生视图被编辑不是"实验数据损坏"，
    但 manifest 里的指纹必须跟着校正，否则下次校验会对不上）。

    老基线里这个文件叫 `content.md`，新口径是 `<原文件名>.md`：读到时顺手改名（
    内容不变、指纹不变），状态记 `moved_from`，老目录不用重冻。
    """
    name = content_file_name(doc)
    want = doc.content_md.encode("utf-8")
    path = out / name
    prev = (manifest.get("document") or {}).get("content_file") or None
    moved_from = None
    if prev and prev != name:
        old = out / prev
        if old.exists():
            # 内容本来就对 → 直接改名（不碰字节，指纹不变）；内容不对 → 删掉，下面按
            # 权威源重写（`state` 会是 restored_missing，如实记录）。
            if not path.exists() and old.read_bytes() == want:
                old.rename(path)
            else:
                old.unlink()
            moved_from = prev
    state = "ok"
    if not path.exists():
        state = "restored_missing"
    elif path.read_bytes() != want:
        state = "restored_diverged"
    if state != "ok":
        path.write_bytes(want)
    want_sha = hashlib.sha256(want).hexdigest()
    doc_meta = manifest.setdefault("document", {})
    changed = False
    # 状态也要落盘：只在内存里记，读回 manifest 的人看不到"这次是补的"还是"本来就对"
    targets = [("content_file", name),
               ("content_file_sha256", want_sha),
               ("content_md_state", state)]
    if moved_from:
        targets.append(("content_md_moved_from", moved_from))
    for key, val in targets:
        if doc_meta.get(key) != val:
            doc_meta[key] = val
            changed = True
    if changed:
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"content_md": state, "chars": len(doc.content_md), "sha256": want_sha}


def load(out_dir: str | Path, *, verify: bool = True) -> tuple[ParsedDocument, dict[str, Partition], dict[str, Any]]:
    """读回固化产物：文档 + {候选名: Partition} + manifest。"""
    out = Path(out_dir)
    mf_path = out / "manifest.json"
    if not mf_path.exists():
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"no manifest.json in {out} (not a frozen experiment)")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"frozen schema_version {manifest.get('schema_version')} "
                           f"!= {SCHEMA_VERSION}; re-freeze instead of guessing")

    doc_rel = manifest["document"]["file"]
    doc_path = out / doc_rel
    if verify:
        got = _sha256(doc_path)
        if got != manifest["document"]["file_sha256"]:
            raise fail(code=ToolErrorCode.INVALID_ARGS,
                       message=f"{doc_rel} was modified after freeze (sha256 mismatch)",
                       detail={"expected": manifest["document"]["file_sha256"],
                               "got": got})
    doc = ParsedDocument.from_delivery(json.loads(doc_path.read_text(encoding="utf-8")))
    doc.validate()
    # 正文派生文件：老基线（比如缺 content.md 的那一时段）读一次就自愈，不必重冻。
    _ensure_content_md(out, doc, manifest)

    parts: dict[str, Partition] = {}
    for ent in manifest["partitions"]:
        pf = out / ent["partition_file"]
        if verify:
            got = _sha256(pf)
            if got != ent["partition_sha256"]:
                raise fail(code=ToolErrorCode.INVALID_ARGS,
                           message=f"{ent['partition_file']} was modified after freeze",
                           detail={"expected": ent["partition_sha256"], "got": got})
        part = Partition.from_dict(json.loads(pf.read_text(encoding="utf-8")))
        if len(part.chunks) != ent["k"]:
            raise fail(code=ToolErrorCode.INVALID_ARGS,
                       message=f"{ent['candidate']}: K mismatch between file and "
                               f"manifest ({len(part.chunks)} vs {ent['k']})")
        # 切点必须落在 content_md 内 —— 固化的东西也要过一遍基本合法性
        for ch in part.chunks:
            if not (0 <= ch.start < ch.end <= len(doc.content_md)):
                raise fail(code=ToolErrorCode.INVALID_ARGS,
                           message=f"{ent['candidate']}: chunk span out of bounds")
        key = ent.get("key") or ent["candidate"]
        # 候选名必须改成固化键：`c1` 的 5 个档位内部都叫 `c1_structural`，
        # 直接拿去打分 → 排名表出现 5 个同名行，ranking 变成一串重复字符串。
        part.candidate = key
        parts[key] = part
    return doc, parts, manifest


def load_es_rows(out_dir: str | Path, candidate: str) -> list[dict[str, Any]]:
    """读回某个候选的 ES 形状 chunk 文档。"""
    out = Path(out_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for ent in manifest["partitions"]:
        if (ent.get("key") or ent["candidate"]) == candidate:
            rows = [json.loads(ln) for ln in
                    (out / ent["es_file"]).read_text(encoding="utf-8").splitlines() if ln]
            if len(rows) != ent["es_rows"]:
                raise fail(code=ToolErrorCode.INVALID_ARGS,
                           message=f"{candidate}: es rows {len(rows)} != {ent['es_rows']}")
            return rows
    raise fail(code=ToolErrorCode.INVALID_ARGS,
               message=f"candidate {candidate!r} not in {out} "
                       f"(have {[e['candidate'] for e in manifest['partitions']]})")