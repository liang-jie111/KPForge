"""把 VLM 转录的**图片内容**写进正文 —— 同时把"哪一段是生成的"变成可判定数据。

## 为什么允许进正文（与设计文档不变量 2 的偏差）

设计文档原话是"图区描述只入 sidecar、绝不写入 content.md"，理由是不想让下游
把模型生成的内容当原文锚定。但把它绝对化会带来两个更糟的后果（实测）：

1. **切分看不见图**：`1、流程图` 这个标题下面只有 `![图1](FIGURE)`，切分器
   认为这一节没有内容，`c3` 把它和上一节 glue、`c1` 把它当成空转场；
2. **抽取拿不到知识**：流程图里那 11 个节点、5 个判断条件（"是否为手工分期还款
   中的状态"、"客户是否认可提前结清金额及实收提前结清手续费"…）才是这一节的
   全部内容，只留在 sidecar 等于永久丢弃。

所以这里改成"**允许进正文，但必须可判定**"：注入的每一段都被一对标记包裹，
并把精确字符区间写进 `parse_meta.generated_spans`、把占比写进
`generated_char_ratio`。下游锚定校验只要拒绝落在这段区间里的 `source_span`，
幻觉拦网就仍然成立 —— 拦住的是"锚定生成内容"，而不是"生成内容存在"。

标记本身也进正文（`【图片内容·VLM转录·非原文·不可锚定】` / `【/图片内容】`）：
让 LLM 抽取时就知道这段不是原文，也让人工排查时一眼能看到边界。
"""

from __future__ import annotations

from typing import Any

from .base import Block, MdBuilder, ParsedDocument

MARK_OPEN = "【图片内容·VLM转录·非原文·不可锚定】"
MARK_CLOSE = "【/图片内容】"


def placeholder_block(block: Block) -> str | None:
    """若这个块就是图片占位符，返回它的位置标记（`![图1](FIGURE)` 的 `图1`）。"""
    text = block.text.strip()
    if not text.startswith("![图"):
        return None
    head, _, _ = text.partition("]")
    return head[2:].strip() or None


def rebuild(doc: ParsedDocument) -> ParsedDocument:
    """用块重建 `content_md`（字节一致，`MdBuilder` 是唯一真值来源）。

    单测保证：不改任何块时重建结果与原文逐字节相同；注入后所有块偏移随之重算，
    不会出现"块偏移与正文错位"这种最难查的错。
    """
    builder = MdBuilder()
    for block in doc.blocks:
        builder.add(Block(kind=block.kind, text=block.text, level=block.level,
                          orig_page=block.orig_page, orig_bbox=block.orig_bbox,
                          meta=dict(block.meta)))
    out = ParsedDocument(
        doc_id=doc.doc_id, source_path=doc.source_path, doc_type=doc.doc_type,
        content_md=builder.text, blocks=builder.blocks,
        sidecar=doc.sidecar, parse_meta=doc.parse_meta,
    )
    return out


def inject_image_text(doc: ParsedDocument,
                      transcripts: dict[str, str]) -> list[dict[str, Any]]:
    """把图内容注入正文，返回生成的区间表（写进 `parse_meta.generated_spans`）。

    `transcripts` 以图片 ref（`fig0001`）为键 —— 用 ref 而不是序号，避免"顺序错位
    就悄悄贴错图"。
    """
    if not transcripts:
        return []
    if not doc.sidecar.get("images"):
        raise ValueError("document has no sidecar.images to match transcripts against")

    refs = {str(im.get("ref")): im for im in doc.sidecar["images"]}
    for ref in transcripts:
        if ref not in refs:
            raise ValueError(f"unknown image ref {ref!r}; known: {sorted(refs)}")

    # 占位符 → ref：占位符写成 `![图1](FIGURE)`，第 k 个图对应 fig000k
    order = {f"fig{idx:04d}": idx for idx, _ in enumerate(doc.sidecar["images"], start=1)}
    open_to_ref = {order[ref]: ref for ref in transcripts if ref in order}

    rebuilt_blocks: list[Block] = []
    for block in doc.blocks:
        mark = placeholder_block(block)
        idx = None
        if mark:
            num = mark.replace("图", "").strip()
            idx = int(num) if num.isdigit() else None
        ref = open_to_ref.get(idx) if idx is not None else None
        text = block.text
        meta = dict(block.meta)
        if ref is not None:
            body = transcripts[ref].strip()
            text = f"{MARK_OPEN}\n{body}\n{MARK_CLOSE}"
            meta.update({"is_generated": True, "image_ref": ref,
                         "image_text_source": "vlm_transcription"})
        rebuilt_blocks.append(Block(kind=block.kind, text=text, level=block.level,
                                    orig_page=block.orig_page,
                                    orig_bbox=block.orig_bbox, meta=meta))

    doc.blocks = rebuilt_blocks
    rebuilt = rebuild(doc)
    doc.content_md = rebuilt.content_md
    doc.blocks = rebuilt.blocks

    spans: list[dict[str, Any]] = []
    for block in doc.blocks:
        if not block.meta.get("is_generated"):
            continue
        spans.append({"start": block.start, "end": block.end,
                      "ref": block.meta.get("image_ref"),
                      "kind": "image_text", "is_generated": True,
                      "marker": MARK_OPEN})
    total = len(doc.content_md)
    generated_chars = sum(s["end"] - s["start"] for s in spans)
    doc.parse_meta["generated_spans"] = spans
    doc.parse_meta["generated_char_count"] = generated_chars
    doc.parse_meta["generated_char_ratio"] = (round(generated_chars / total, 6)
                                              if total else 0.0)
    doc.parse_meta["image_text_policy"] = "injected_transcription_with_spans"
    return spans


def is_generated_span(doc: ParsedDocument, start: int, end: int) -> bool:
    """这段偏移是否落进了"生成内容"区（锚定校验必须拒绝这种 span）。"""
    for span in doc.parse_meta.get("generated_spans") or []:
        if start < span["end"] and span["start"] < end:
            return True
    return False


def parse_with_image_text(path: str, *, media_dir: str | None, client: Any,
                          endpoint: Any = None, reuse_sidecar: bool = True,
                          ) -> tuple[ParsedDocument, dict[str, Any]]:
    """解析 + 挖图 + VLM 转录 + 注入正文，一步到位（CLI 与自由脚本共用）。

    顺序不能换：必须先把像素挖出来（`parse_doc(media_dir=...)` 才会把
    `media/figNNNN.*` 落盘），VLM 才有东西可读；转录必须在**块化之后**注入，
    这样注入的那段会成为独立的块（切分器能把它当成一个语义单元）。
    """
    from .textlayer import detect_type, parse_doc, parse_docx, parse_native
    from .vlm import describe_doc_images

    # **必须按真实类型派发**：`parse_doc` 是 Word 97-2003（`.doc`）的分支，把 `.docx`
    # 塞给它，doc_type 会变成 "doc"，`.pdf`/`.html` 更是直接走错解析器。
    # 这条路径以前只在 `.doc` 语料上跑过，所以一直没暴露（服务要收 docx/pdf 才撞上）。
    kind = detect_type(path)
    if kind == "docx":
        doc = parse_docx(path, media_dir=media_dir)
    elif kind == "doc":
        doc = parse_doc(path, media_dir=media_dir)
    else:
        # pdf/html/txt/md：图片抽取尚未实现，先给纯文本层（不假装做了转录）
        doc = parse_native(path)
    if not (doc.sidecar.get("images") or []):
        return doc, {"described": 0, "skipped": 0, "prompt_tokens": 0,
                     "completion_tokens": 0, "calls": 0}
    from .media_store import (doc_media_dir, merge_into_sidecar,
                              reusable_transcriptions, TRANSCRIPTION_PROMPT_VERSION)

    media_root = str(media_dir) if media_dir else str(doc_media_dir(path))
    reused: dict[str, str] = ({}
                              if not reuse_sidecar else
                              reusable_transcriptions(media_root,
                                                      doc.sidecar["images"]))
    if not reused:
        summary = describe_doc_images(doc, client, endpoint=endpoint)
        transcripts = {str(im["ref"]): str(im["transcription"])
                       for im in doc.sidecar["images"] if im.get("transcription")}
        summary = {**summary, "reused_from_sidecar": 0}
    else:
        # **不再重付**：同一张图（sha256 一致）、同一提示词口径，早就问过了。
        # 只把复用的转录写回 sidecar 条目，让下游读到的结构与新算的一模一样。
        model_id = (str(endpoint) if endpoint else None)
        for im in doc.sidecar["images"]:
            ref = str(im.get("ref") or "")
            if ref in reused:
                im["transcription"] = reused[ref]
                im["transcription_is_generated"] = True
                im["transcription_reused"] = True
                im["transcription_model"] = model_id
        transcripts = dict(reused)
        summary = {"described": 0, "skipped": 0, "prompt_tokens": 0,
                   "completion_tokens": 0, "calls": 0,
                   "reused_from_sidecar": len(reused)}
    if reused or transcripts:
        merge_into_sidecar(media_root, doc, source_path=str(path),
                           model_id=(str(endpoint) if endpoint else None),
                           prompt_version=TRANSCRIPTION_PROMPT_VERSION)
    if transcripts:
        inject_image_text(doc, transcripts)
        doc.validate()
    return doc, summary


def generated_block_spans(doc: ParsedDocument) -> list[tuple[int, int]]:
    """生成内容块的绝对区间（切分要把它当不可分单元，像表格一样）。

    为什么必须原子：转录本身是"标题 / 节点 / 走向"的结构化列表，从中间下刀
    会得到"从边列表半截开始"的块（实测 c3 就在转录中间切了一刀），下游读不懂。
    """
    spans = [(int(s["start"]), int(s["end"]))
             for s in (doc.parse_meta.get("generated_spans") or [])]
    return sorted(spans)