"""切分服务的内核：一次请求 → 一个可交付分区。

设计原则 —— **不另起一套策略**。这里逐个调用与 CLI 完全相同的库函数
（`parse_native` / `parse_with_image_text` / `chunk_structural` /
`chunk_model_split` / `chunk_topic` / `build_doc_view` / `select_partition` /
`contextualize_partition`），所以"CLI 跑出来什么，服务就返回什么"。
`tests/test_service_chunk.py` 拿 CLI 的 c1 切点做回归，防止两条路悄悄分叉。

两种输入形态（**同一个入口**）：

| 形态 | 上游传什么 | 走法 |
|---|---|---|
| `document` | 文件字节（docx/doc/pdf/html/md/txt） | 先解析（含图片转录）再切 |
| `raw` | 纯文本 + 带后缀的 filename（`.md`/`.txt`） | 跳过**文档格式解析**，直接建块再切 |

`raw` 只跳过"格式解析"（ooxml/PDF/OCR/图片），**不跳过建块**：c1 的输入是一张块表
（段落、`#` 标题、表格原子），没有块表就没有节树与原子切分。对 md/txt 来说建块是
毫秒级的；两条形态走同一个 `parse_native`，保证规则、门禁、守卫只有一份。

filename 的**后缀是有语义的**：它决定 `doc_type`、决定要不要挖图转录、也决定 raw 形态
能不能被接受（raw 只收 `.md`/`.txt`/`.markdown`，传 `.docx` 的纯文本是自相矛盾）。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

# 后缀 → 解析路线。**这张表就是"后缀语义"的唯一事实来源。**
TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
DOC_SUFFIXES = {".docx", ".doc", ".pdf", ".html", ".htm"}
ALL_SUFFIXES = TEXT_SUFFIXES | DOC_SUFFIXES

ROUTES = ("auto", "all", "c1")
WANTS = ("chunks", "rows", "resolved")
# `content` 给哪一版：**只有 `raw`（原文逐字）**。
#
# 历史：曾经有三种——`extract`（块头 + 正文标记，会给块加行）、`annotated`（原文 +
# 内联补注）、`raw`。现在前两种都下线了：
#   * `extract` → 400 `head_retired`（块头里的信息 tags 全都有：doc/path/doc_scope/block/role/deictic）
#   * 内联补注（`《X》（内容不在本文档）`、`5809（产品名）`）→ 下线：引用关系改由下游的
#     引用型知识模态（`network/graph`）承载，正文不再插字，`content` 恒等于 `text`。
# `annotated` 保留为**兼容别名**（等价 `raw`），因为 KS 侧正在发这个值，不能让它 400。
CONTENT_MODES = ("raw", "annotated")
RETIRED_CONTENT_MODES = {
    "extract": "块头已下线：语境走 tags（doc/path/doc_scope/block/role/deictic）；"
               "要人读版块头请用离线交付件（`_ctx/*.md`）",
}

MEDIA_ROOT = os.getenv("KPF_MEDIA_ROOT", "_media")


class ServiceError(Exception):
    """带 HTTP 语义的服务错误（controller 直接映射成状态码）。"""

    def __init__(self, message: str, *, status: int = 400, code: str = "invalid_input",
                 detail: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "detail": self.detail}


def resolve_suffix(filename: str, *, raw: bool) -> str:
    """校验并返回小写后缀。后缀错了要在**动手之前**报错，不能解析到一半才发现。"""
    suffix = Path(filename or "").suffix.lower()
    if not suffix:
        raise ServiceError(
            f"filename 缺少后缀，无法判断文档类型: {filename!r}",
            status=422, code="missing_suffix",
            detail={"filename": filename, "allowed": sorted(ALL_SUFFIXES)})
    if raw:
        if suffix not in TEXT_SUFFIXES:
            raise ServiceError(
                f"raw 形态只接受纯文本后缀 {sorted(TEXT_SUFFIXES)}，收到 {suffix!r}",
                status=422, code="raw_suffix_mismatch",
                detail={"filename": filename})
    elif suffix not in ALL_SUFFIXES:
        raise ServiceError(
            f"不支持的文档类型 {suffix!r}（多源文档解析只支持 {sorted(ALL_SUFFIXES)}）",
            status=422, code="unsupported_type",
            detail={"filename": filename, "allowed": sorted(ALL_SUFFIXES)})
    return suffix


def chunk_request(
    *,
    filename: str,
    data: bytes | None = None,
    raw_text: str | None = None,
    token_limit: int = 3000,
    route: str = "auto",
    floor: int = 30,
    floor_ratio: float = 0.25,
    k_target: int = 1,
    pseudo_headings: bool = True,
    image_text: bool = True,
    with_context: bool = True,
    want: str = "chunks",
    content_mode: str = "raw",
    include_md: bool = True,
    include_line_offsets: bool = False,
    probe: bool = False,
    probe_repeats: int = 2,
    project_id: str = "kpforge-service",
    doc_id: str | None = None,
    doc_title: str = "",
    tmp_root: str | None = None,
    media_root: str | None = None,
) -> dict[str, Any]:
    """跑一次完整切分。抛出 `ServiceError` 表示请求有问题，其余异常原样上抛。"""
    if route not in ROUTES:
        raise ServiceError(f"route 只能是 {ROUTES}，收到 {route!r}", status=400,
                           code="bad_route")
    if content_mode in RETIRED_CONTENT_MODES:
        raise ServiceError(RETIRED_CONTENT_MODES[content_mode], status=400,
                           code="head_retired")
    if content_mode not in CONTENT_MODES:
        raise ServiceError(f"content_mode 只能是 {CONTENT_MODES}，收到 {content_mode!r}",
                           status=400, code="bad_content_mode")
    if want not in WANTS:
        raise ServiceError(f"want 只能是 {WANTS}，收到 {want!r}", status=400,
                           code="bad_want")
    if int(token_limit) <= 0:
        raise ServiceError("token_limit 必须为正整数", status=400,
                           code="bad_token_limit")
    raw = raw_text is not None
    if raw and data is not None:
        raise ServiceError("raw_text 与 file 只能给一个", status=400,
                           code="ambiguous_input")
    if not raw and data is None:
        raise ServiceError("没有输入：给 file（多源文档）或 raw_text（纯文本）",
                           status=400, code="no_input")
    suffix = resolve_suffix(filename, raw=raw)
    payload = data if not raw else str(raw_text).encode("utf-8")
    stem = Path(filename).stem or "doc"
    started = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix="kpchunk-", dir=tmp_root))
    try:
        return _run(
            tmp_dir=tmp_dir, suffix=suffix, payload=payload, doc_id=doc_id or stem,
            stem=stem, raw=raw, filename=filename, token_limit=int(token_limit),
            route=route, floor=int(floor), floor_ratio=float(floor_ratio),
            k_target=int(k_target), pseudo_headings=bool(pseudo_headings),
            image_text=bool(image_text), with_context=bool(with_context),
            want=want, probe=bool(probe), probe_repeats=int(probe_repeats),
            content_mode=content_mode, include_md=bool(include_md),
            include_line_offsets=bool(include_line_offsets),
            project_id=project_id, media_root=media_root, started=started,
            doc_title=str(doc_title or ""))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run(*, tmp_dir: Path, suffix: str, payload: bytes, doc_id: str, stem: str,
         raw: bool, filename: str, token_limit: int, route: str, floor: int,
         floor_ratio: float, k_target: int, pseudo_headings: bool, image_text: bool,
         with_context: bool, want: str, probe: bool, probe_repeats: int,
         content_mode: str, include_md: bool, include_line_offsets: bool,
         project_id: str, media_root: str | None, started: float,
         doc_title: str = "") -> dict[str, Any]:
    from ..chunk.context import build_doc_view
    from ..chunk.resolve import contextualize_partition, verify_resolved
    from ..chunk.select import select_partition
    from ..chunk.structural import Partition, chunk_structural, estimate_tokens
    from ..config import DEFAULT_CONFIG
    from ..harness.wiring import build_registry, new_context
    from ..index.es_doc import chunk_docs, line_of
    from ..parse import textlayer
    from ..parse.image_text import parse_with_image_text

    src = tmp_dir / f"{stem}{suffix}"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(payload)
    content_sha = hashlib.sha256(payload).hexdigest()

    ctx = new_context(src, run_root=tmp_dir / "runs")
    reg = build_registry()

    # ---- 1. 解析 ------------------------------------------------------------ #
    if suffix in TEXT_SUFFIXES:
        # 纯文本没有像素可挖，VLM 一步都不该走（image_text 开着也不走）
        doc = textlayer.parse_native(str(src))
        images = {"described": 0, "skipped": 0, "calls": 0,
                  "not_applicable": "text_input"}
    elif image_text:
        # 媒体目录按**内容 sha256** 命名，而不是按文件名主干：同一份文件换个
        # 文件名上传，转录结果仍然命中缓存（按名字命名会让每次上传都重付一遍 VLM，
        # 而且往 _media/ 里堆一地按上传名建的空目录）。
        media_dir = Path(media_root or MEDIA_ROOT) / content_sha[:16]
        doc, images = parse_with_image_text(
            str(src), media_dir=str(media_dir),
            client=ctx.llm, endpoint=DEFAULT_CONFIG.vlm)
    else:
        doc = textlayer.parse_native(str(src))
        images = {"disabled": True}

    if not doc.content_md.strip():
        raise ServiceError("解析结果为空：可能是纯图片扫描件或加密文档；"
                           "若已关掉 image_text 可打开它走 VLM 整页转录",
                           status=422, code="empty_content",
                           detail={"doc_type": doc.doc_type, "images": images})

    # ---- 2. 结构审计 → 路由 ------------------------------------------------ #
    # doc_view.v5（P0）：默认关；开了才付一次模型调用（Bedrock DS 3.2，1 次/文档）。
    # 视图只影响块头与 tags，**不驱动切分** —— 切点仍由 c1/c2/c3 + 门禁决定。
    view_judge = None
    if getattr(DEFAULT_CONFIG, "doc_view_model", False):
        from ..chunk.view_model import BedrockViewJudge

        view_judge = BedrockViewJudge(
            url=DEFAULT_CONFIG.view_model_url,
            api_key=DEFAULT_CONFIG.view_model_key,
            model=DEFAULT_CONFIG.view_model_name,
            proxy=DEFAULT_CONFIG.view_model_proxy or None,
            max_tokens=DEFAULT_CONFIG.view_model_max_tokens,
            timeout=DEFAULT_CONFIG.view_model_timeout,
            retries=getattr(DEFAULT_CONFIG, "view_model_retries", 2),
            gist=bool(int(getattr(DEFAULT_CONFIG, "view_gist", "0") or 0)),
            cache_path=DEFAULT_CONFIG.view_model_cache or None)
        if not view_judge.available():
            view_judge = None
    from ..chunk.view_model import derive_title_from_filename
    # 标题派生优先用上游给的**原始名**（`doc_title`），其次才是落盘文件名：
    # KS 会把上传件改名成 `doc_<id>.docx`，只用文件名派生就只剩哈希名，版本口径一起丢。
    title_hint = str(doc_title or "").strip() or str(filename or "").strip()
    view = build_doc_view(doc, judge=view_judge,
                          filename=(str(doc_title or "").strip() or filename))
    # `doc` 是**每块必带**的全局背景，所以标题必须有值：正文标题 → doc_title → 文件名派生 → 原文件名。
    # 注意这不是"块标题"：块内的 `#` 是块级小标题（`三、注意事项`），不能拿来当文档标题。
    if not str(view.get("title") or "").strip():
        view["title"] = (derive_title_from_filename(title_hint)
                         or str(title_hint or "").strip())
        view["title_source"] = "doc_title" if str(doc_title or "").strip() else "filename"
    audit = (view.get("stats") or {}).get("structure_audit") or {}
    run_models = (True if route == "all"
                  else False if route == "c1"
                  else not bool(audit.get("trusted")))

    # ---- 3. c1（零模型） ---------------------------------------------------- #
    c1 = chunk_structural(doc, token_limit=token_limit,
                          pseudo_headings=pseudo_headings)
    cands: list[tuple[str, Any]] = [("c1_structural", c1)]
    telemetry: dict[str, Any] = {
        "c1_structural": {"calls": 0, "token_limit": token_limit,
                          "pseudo_headings": (c1.meta or {}).get("pseudo_headings") or {}}}
    failures: list[dict[str, Any]] = []

    # ---- 4. c2/c3（只在需要时真跑模型） ------------------------------------ #
    if run_models:
        for tool, base in (("chunk_model_split", "c2_model_split"),
                           ("chunk_topic", "c3_topic")):
            attempts: list[dict[str, Any]] = []
            for attempt in range(3):
                res = reg.call(tool, ctx, document=doc.to_delivery(),
                               token_limit=token_limit)
                if res.ok:
                    # 工具边界回来的是 **dict**（`Partition.to_dict()`），而
                    # `chunk_structural` 给的是 Partition 对象 —— 两种混在 `cands`
                    # 里，后面的 `partition_integrity` 就会 `'dict' object has no
                    # attribute 'chunks'`。以前只在 route=auto 且结构可信时跑，
                    # 模型分支从没被走热（一篇 docx 结构不可信就必炸）。
                    part = res.data["partition"]
                    if isinstance(part, dict):
                        part = Partition.from_dict(part)
                    cands.append((base, part))
                    attempts.append({"attempt": attempt, "ok": True,
                                     "k": part.k})
                    telemetry[base] = {"attempts": attempts, "sampled": True,
                                       **(res.data.get("telemetry") or {})}
                    break
                attempts.append({"attempt": attempt, "ok": False,
                                 "reason": str(getattr(res.error, "message",
                                                       res.error))[:200]})
            else:
                failures.append({"candidate": base, "attempts": attempts})
                telemetry[base] = {"attempts": attempts, "failed": True}

    # ---- 5. 可选：ChunkScore + probe（跨候选排序才需要） ------------------- #
    scores: dict[str, dict[str, Any]] = {}
    measurement: dict[str, Any] = {}
    if probe and len(cands) > 1:
        score_res = reg.call("chunk_score", ctx,
                             partitions=[p.to_dict() for _, p in cands],
                             document=doc.to_delivery(), token_limit=token_limit,
                             use_llm=True, use_embedder=True)
        score_rows = (((score_res.data or {}).get("table") or {}).get("rows") or []
                      if score_res.ok else [])
        for row in score_rows:
            scores.setdefault(row["candidate"], {})["chunkscore"] = row.get("chunkscore")
        health: dict[str, list[float]] = {}
        for _ in range(max(1, probe_repeats)):
            out = reg.call("chunk_downstream_quality", ctx,
                           partitions=[p.to_dict() for _, p in cands])
            if out.ok:
                for name, value in (out.data.get("health") or {}).items():
                    if value is not None:
                        health.setdefault(name, []).append(float(value))
        for name, vals in health.items():
            scores.setdefault(name, {})["probe_health"] = round(sum(vals) / len(vals), 6)
        measurement = {"chunkscore_rows": score_rows,
                       "probe_repeats": probe_repeats,
                       "score_ok": score_res.ok,
                       "probe_degraded": (score_res.data or {}).get("degraded_reasons")
                       if score_res.ok else None}

    # ---- 6. 门禁 + 排序 ---------------------------------------------------- #
    by_name = {base: part for base, part in cands}
    selection = select_partition(
        doc, cands, scores=scores or None,
        floor_tokens=floor, floor_ratio=floor_ratio, k_target=k_target,
        token_limit=token_limit, audit=audit)

    selected_name = selection.get("selected")
    if not selected_name:
        blocking = list((audit or {}).get("blocking") or [])
        if blocking:
            hint = (f"结构审计不可信（{'、'.join(blocking)}：示例 "
                    f"{(audit.get('orphan_examples') or audit.get('empty_leaf_examples') or [])[:4]}），"
                    f"由节树派生的 c1 被踢出候选池；改用 route=auto/all 让模型候选参与，"
                    f"或修复文档的标题层级（编号行若其实是标题，需要按标题样式重排版）")
        else:
            hint = "G1–G6 全灭，看 detail.candidates 里各候选的 status/warnings"
        raise ServiceError(
            f"没有任何候选通过门禁：{hint}",
            status=422, code="no_candidate",
            detail={"status": selection.get("status"),
                    "structure_audit": audit,
                    "candidates": [{"name": n, "k": p.k} for n, p in cands]})
    selected = by_name[selected_name]

    # ---- 7. 语境化（零调用） ------------------------------------------------ #
    resolved: dict[str, Any] | None = None
    resolved_problems: list[str] = []
    if with_context:
        resolved = contextualize_partition(doc, selected, view, key=selected_name)
        resolved_problems = verify_resolved(doc, resolved) or []
    resolved_chunks = (resolved or {}).get("chunks") or []

    # ---- 8. 出口形状 -------------------------------------------------------- #
    from ..chunk.context import section_at
    from ..chunk.view_model import rules_deictic, tags_for_chunk

    rows = chunk_docs(selected, doc, project_id=project_id, tag=selected_name)
    chunks_out: list[dict[str, Any]] = []
    for i, (row, ch) in enumerate(zip(rows, selected.chunks)):
        resolved_item = resolved_chunks[i] if i < len(resolved_chunks) else None
        # 块头下线后正文里不再有多出来的行：`content` 的第 1 行永远是 md 第 line_start 行，
        # `content_head_lines` 保留字段但恒为 0（老调用方按它减行也不会算错）。
        head_lines = 0
        if content_mode == "raw":
            content = ch.text
        else:
            # 补注已下线：`content` 恒等于原文逐字（annotated 只是兼容别名）
            content = ch.text
        crumbs = resolved_chunks[i].get("crumbs") if i < len(resolved_chunks) else None
        sec = section_at(view, ch.start)
        deictic_in_block = [d for view_sec in (view.get("sections") or [])
                            for d in (view_sec.get("deictic") or [])
                            if ch.start <= (d.get("span") or [0, 0])[0] < ch.end]
        if not deictic_in_block:
            # 模型没开 / 没给指代时，规则层按"指代词之前的小标题/章标题"确定性落地。
            # 关键字 `kp_ctx=v3` 已经告诉下游这是规则层的结果，可信度照样可比。
            deictic_in_block = rules_deictic(
                ch.text, caption=(resolved_item or {}).get("caption") or "",
                section=(sec or {}).get("text") or "")
        tags = tags_for_chunk(view, sec, crumbs=crumbs or (),
                              caption=(resolved_item or {}).get("caption"),
                              deictic=deictic_in_block, candidate=selected_name)
        chunks_out.append({
            "chunk_id": row["chunk_id"],
            "chunk_index": i,
            "content": content,          # **原文逐字**（与切片 text 恒等，不再重复出一个 text 字段）
            "line_start": row["line_start"],
            "line_end": row["line_end"],
            "char_start": ch.start,
            "char_end": ch.end,
            "tokens": estimate_tokens(ch.text),
            "boundary_kind": ch.boundary_kind,
            "crumbs": crumbs,
            "kp_candidate": selected_name,
            "chunk_backend": "kpforge",
            # extract 视图在正文前多出来的行数；annotated/raw 恒为 0。
            # 行号引用协议（KS v6 的 source_lines）要把相对行号映射回 md 时用这个减。
            "content_head_lines": head_lines,
            # 语境化元信息（`kp_ctx v5` 词表，我们定；KS 只透传进 ES 的 tags）
            "tags": tags,
        })
        row["content"] = content                 # rows 也带语境化后的正文
        row["kp_candidate"] = selected_name
        row["chunk_backend"] = "kpforge"
        row["char_start"], row["char_end"] = ch.start, ch.end
        row["token_count"] = chunks_out[-1]["tokens"]
        row["tags"] = tags                     # 供 KS 直接写进 doc_chunks.tags

    md_block: dict[str, Any] | None = None
    if include_md:
        # **切点/行号都是相对这份 MD 的**，所以溯源展示要的就是它：KS 把原文件
        # （docx/doc/pdf）存进 data_dir 只能下载不能高亮，前端要靠这份 MD + 行号渲染。
        md = doc.content_md
        line_starts = [0]
        for i, ch_char in enumerate(md):
            if ch_char == "\n":
                line_starts.append(i + 1)
        md_block = {
            "content": md,
            "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
            "chars": len(md),
            "lines": md.count("\n") + 1,
            "source": "input" if raw else "parsed",
            # VLM 生成段的区间：前端要能标明"这段不是原文"
            "generated_spans": list((doc.parse_meta or {}).get("generated_spans") or []),
        }
        if include_line_offsets:
            md_block["line_offsets"] = line_starts

    # **结构大纲**（零模型、纯规则）：agent 化抽取的"地图" —— 模型不必要先读全文，
    # 拿这份 `line/end_line/level/text` 就能决定"要不要去看下一节/上一节的原文"。
    # 与 `doc_view.sections` 不同：这里的行号是**md 行号**（可直接喂 read_lines），
    # 且与模型有没有跑无关，稳定可比。
    from ..chunk.context import section_ranges
    outline = [
        {"line": line_of(doc.content_md, int(sec["start"]), ),
         "end_line": line_of(doc.content_md, int(sec["end"])),
         "level": sec.get("level"),
         "text": str(sec.get("text") or ""),
         "path": list(sec.get("path") or [])}
        for sec in section_ranges(doc)
    ]

    out: dict[str, Any] = {
        "ok": True,
        "outline": outline,
        "doc_id": doc_id,
        "input_kind": "raw" if raw else "document",
        "filename": filename,
        "doc_type": doc.doc_type,
        "sha256": content_sha,
        "chars": doc.char_count,
        "image_text": images,
        "parse_meta": {
            "route": (doc.parse_meta or {}).get("parse_route"),
            "structure_audit": audit,
            "sections": len((view.get("sections") or [])),
            # 标题是怎么来的、两个推断开关实际生效了没有 —— 灰度对照就靠这几个字段，
            # 别让它只活在内部 parse_meta 里（以前响应里看不到，灰度只能靠猜）。
            "heading_source": (doc.parse_meta or {}).get("heading_source"),
            "heading_counts_by_source": (doc.parse_meta or {}).get(
                "heading_counts_by_source"),
            "heading_rules": (doc.parse_meta or {}).get("heading_rules"),
            "word_format": (doc.parse_meta or {}).get("word_format"),
            # doc_view 摘要：语义视图是谁产的、模型调了几次、验证丢了几条
            "doc_view": {
                "schema_version": view.get("schema_version"),
                "generated_by": (view.get("stats") or {}).get("generated_by"),
                "model_calls": (view.get("stats") or {}).get("model_calls"),
                "view_sha": (view.get("stats") or {}).get("view_sha"),
                "model_view_error": (view.get("stats") or {}).get("model_view_error"),
                "title": view.get("title"),
                "title_source": view.get("title_source"),
                "owners": [i.get("label") for i in view.get("owners") or []],
                "products": [i.get("label") for i in view.get("products") or []],
                "teams": [i.get("label") for i in view.get("teams") or []],
                "systems": [i.get("label") for i in view.get("systems") or []],
                "external_docs": [i.get("label") for i in view.get("external_docs") or []],
                # 术语给 `label: value`（下游要解释，不只是名字）；每节 gist 也下发 ——
                # 有了这些，响应自身就够审计，不必再额外 dump 全文视图。
                # 节级 `role` 已删除（2026-11-27）：块级文体标签对抽取无益，还会带偏模态判断。
                "definitions": [{"label": i.get("label"), "value": i.get("value")}
                                for i in view.get("definitions_model") or []],
                "global_notes": [i.get("label") for i in view.get("global_notes") or []],
                "sections": [{"text": (s.get("text") or "")[:40],
                              "gist": s.get("gist") or ""}
                             for s in view.get("sections") or []],
                "verification": ((view.get("stats") or {}).get("view_model") or {}).get(
                    "verification"),
            },
        },
        "route_effective": ("all" if run_models else ("c1" if route == "c1" else "auto")),
        "content_mode": content_mode,
        "model_candidates": "run" if run_models else "skipped",
        "selection": {
            "selected": selected_name,
            "candidate": getattr(selected, "candidate", selected_name),
            "k": selected.k,
            "status": selection.get("status"),
            "relaxed_gates": selection.get("relaxed_gates"),
            "warnings": selection.get("warnings"),
            "knobs": {"token_limit": token_limit, "floor": floor,
                      "floor_ratio": floor_ratio, "k_target": k_target,
                      "pseudo_headings": pseudo_headings},
            "ranking": selection.get("ranking"),
        },
        "candidates": [{"name": n, "k": p.k,
                        "cuts": [line_of(doc.content_md, c) for c in p.boundaries()]}
                       for n, p in cands],
        "failures": failures,
        "telemetry": {**telemetry, "measurement": measurement, "images": images,
                      "ms": int((time.time() - started) * 1000)},
        "degraded": ([f"resolve_selfcheck: {resolved_problems[:3]}"]
                     if resolved_problems else []),
        "stats": {
            "k": selected.k, 
            "max_chunk_tokens": max((estimate_tokens(c.text) for c in selected.chunks),
                                    default=0),
            "total_tokens": sum(estimate_tokens(c.text) for c in selected.chunks),
        },
    }
    if md_block is not None:
        out["md"] = md_block
    if want == "rows":
        out["chunks"] = rows
    elif want == "resolved":
        out["chunks"] = resolved_chunks
        out["resolved"] = resolved
    else:
        out["chunks"] = chunks_out
    return out