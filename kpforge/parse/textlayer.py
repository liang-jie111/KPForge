"""L0 原生文本层 + L1 版面重建 (no model calls).

Formats handled without any OCR/VLM:
    .docx  -> zip + word/document.xml  (stdlib only, no python-docx needed)
    .pdf   -> pymupdf text layer, with block bboxes; column detection = L1-lite
    .md/.txt/.markdown
    .html  -> tag strip with heading preservation

Design notes
------------
* We never rewrite text (no spelling/unicode normalisation). The only
  transformations are structural: dropping page headers/footers and ordering
  blocks. That keeps `source_span` aligned with what a human reads.
* Heading levels are inferred from font size ranks for PDFs and from style names
  for docx. A document whose headings cannot be inferred reliably is flagged via
  `parse_meta["heading_fidelity"] = "low"` so routing knows not to trust
  `has_explicit_structure`.
"""

from __future__ import annotations

import html as html_mod
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..core.types import ToolError, ToolErrorCode, ToolFailure, fail
from .base import Block, MdBuilder, ParsedDocument
from .headings import HEADING_CONFIDENCE, classify_numbered_chains

_NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

SUPPORTED_TEXT = {".md", ".markdown", ".txt"}
SUPPORTED_HTML = {".html", ".htm"}
SUPPORTED_DOCX = {".docx"}
SUPPORTED_DOC = {".doc"}
SUPPORTED_PDF = {".pdf"}


def detect_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in SUPPORTED_TEXT:
        return "text"
    if suffix in SUPPORTED_HTML:
        return "html"
    if suffix in SUPPORTED_DOCX:
        return "docx"
    if suffix in SUPPORTED_DOC:
        return "doc"
    if suffix in SUPPORTED_PDF:
        return "pdf"
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        return "image"
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    return "unknown"


def _pdf_blocks(page: Any, page_no: int) -> list[dict[str, Any]]:
    """一页的文字块（`dict` 模式），带字号、bbox 与"是不是独立一行"的信息。"""
    out: list[dict[str, Any]] = []
    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:                       # 0 = 文本块，1 = 图片
            continue
        lines: list[str] = []
        sizes: list[float] = []
        for line in blk.get("lines", []):
            spans = [sp for sp in line.get("spans", []) if (sp.get("text") or "").strip()]
            if not spans:
                continue
            lines.append("".join(sp["text"] for sp in spans))
            sizes.extend(float(sp.get("size") or 0) for sp in spans)
        text = "\n".join(lines).strip()
        if not text:
            continue
        x0, y0, x1, y1 = blk.get("bbox", (0, 0, 0, 0))
        out.append({"text": text, "bbox": [round(v, 2) for v in (x0, y0, x1, y1)],
                    "size": max(sizes) if sizes else 0.0, "page": page_no,
                    "x0": x0, "x1": x1, "y0": y0})
    return out


def _pdf_columns(blocks: list[dict[str, Any]], page_width: float) -> bool:
    """两栏判定：把块按"左边距/右边距"分堆，看是否有一整列都落在中线右侧。

    粗糙但够用 —— 它只用来决定读序（先左栏读完再右栏），判断错了也只是读序退回
    y 优先，不会改变任何文字内容，所以 `reading_order_confidence` 照实写 < 1.0。
    """
    if len(blocks) < 4:
        return False
    mid = page_width / 2.0
    # 用**块中心**判栏，不用左右边界：一栏里的长句会越过中线（实测左栏那句
    # "Deviations require written approval…" x1=347 > 中线 297），按边界判会把它
    # 归到右栏，读序就变成"左→右栏开头→左栏尾巴→右栏"。
    left = [b for b in blocks if (b["x0"] + b["x1"]) / 2 < mid]
    right = [b for b in blocks if (b["x0"] + b["x1"]) / 2 >= mid]
    containing = [b for b in blocks if b["x0"] < mid < b["x1"]]
    return (len(left) >= 2 and len(right) >= 2
            and len(containing) <= max(2, len(blocks) // 3))


def parse_pdf(path: str | Path) -> ParsedDocument:
    """PDF：读文字层（pymupdf）。没有文字层的扫描件只标 `needs_ocr`，不猜内容。

    标题级别按**字号排名**推断（正文用字符数最多的字号，往上每档一级）。这是启发式，
    所以 `reading_order_confidence < 1.0`、`heading_fidelity` 最高只到 `medium`。
    """
    path = Path(path)
    try:
        import pymupdf
    except ImportError:                                # pragma: no cover
        try:
            import fitz as pymupdf
        except ImportError:
            raise fail(code=ToolErrorCode.UNSUPPORTED,
                       message="pymupdf is required to read PDF text layers",
                       detail={"path": str(path)})
    try:
        pdf = pymupdf.open(str(path))
    except Exception as exc:                           # noqa: BLE001
        raise fail(code=ToolErrorCode.PARSE_FAILED,
                   message=f"cannot open PDF: {type(exc).__name__}: {exc}",
                   detail={"path": str(path)})

    raw_blocks: list[dict[str, Any]] = []
    multi_column = False
    with pdf:
        page_count = pdf.page_count
        for pno, page in enumerate(pdf, start=1):
            blocks = _pdf_blocks(page, pno)
            if _pdf_columns(blocks, page.rect.width):
                multi_column = True
                mid = page.rect.width / 2.0
                # 先左栏（x1 <= mid）按 y 排，再右栏按 y 排：不能按全局 y 交错读
                blocks.sort(key=lambda b: (0 if (b["x0"] + b["x1"]) / 2 < mid else 1,
                                            b["y0"], b["x0"]))
            raw_blocks.extend(blocks)

    char_total = sum(len(b["text"]) for b in raw_blocks)
    if char_total == 0:
        doc = ParsedDocument(
            doc_id=path.stem, source_path=str(path), doc_type="pdf",
            content_md="", blocks=[], sidecar={},
            parse_meta={
                "parse_route": "L0", "parser": "pymupdf", "parser_version": "0.1.0",
                "needs_ocr": True, "multi_column": multi_column,
                "heading_count": 0, "heading_source": "none",
                "heading_fidelity": "low", "ocr_char_ratio": 0.0,
                "reading_order_confidence": 0.0, "generated_char_ratio": 0.0,
                "page_count": page_count,
            },
        )
        return doc

    # 正文字号 = 按字符数加权的众数
    by_size: Counter[float] = Counter()
    for b in raw_blocks:
        by_size[round(b["size"], 1)] += len(b["text"])
    body_size = by_size.most_common(1)[0][0]
    sizes = sorted({round(b["size"], 1) for b in raw_blocks if b["size"] > body_size + 0.5},
                   reverse=True)
    level_of = {sz: i + 1 for i, sz in enumerate(sizes[:6])}

    builder = MdBuilder()
    for b in raw_blocks:
        size = round(b["size"], 1)
        level = level_of.get(size, 0)
        text = re.sub(r"\s*\n\s*", " ", b["text"]).strip()
        if not text:
            continue
        if level:
            builder.add(Block(kind="heading", text=text, level=level,
                              orig_page=b["page"], orig_bbox=b["bbox"],
                              meta={"heading_source": "pdf_font_size"}))
        else:
            builder.add(Block(kind="paragraph", text=text,
                              orig_page=b["page"], orig_bbox=b["bbox"]))

    heading_count = len([b for b in builder.blocks if b.kind == "heading"])
    doc = ParsedDocument(
        doc_id=path.stem, source_path=str(path), doc_type="pdf",
        content_md=builder.text, blocks=builder.blocks, sidecar={},
        parse_meta={
            "parse_route": "L0", "parser": "pymupdf", "parser_version": "0.1.0",
            "needs_ocr": False, "multi_column": multi_column,
            "page_count": page_count,
            "heading_count": heading_count,
            "heading_source": "pdf_font_size" if heading_count else "none",
            "heading_fidelity": "medium" if heading_count else "low",
            "ocr_char_ratio": 0.0,
            # 字号排名 + 栏检测都是启发式，不假装 1.0。
            "reading_order_confidence": 0.75,
            "generated_char_ratio": 0.0,
        },
    )
    doc.validate()
    return doc


_IMG_MAGIC = (("png", b"\x89PNG\r\n\x1a\n"), ("jpg", b"\xff\xd8\xff"),
              ("gif", b"GIF8"), ("webp", b"RIFF"), ("bmp", b"BM"))


def _image_format(payload: bytes) -> str | None:
    for fmt, magic in _IMG_MAGIC:
        if payload.startswith(magic):
            return fmt
    return None


def _word_markdown(path: Path,
                   first_para_guard: bool | None = None,
                   ) -> tuple[str, list[bytes], dict[str, Any]]:
    """Word（`.doc` / `.docx` 都走这条）→ `(markdown, 可用图片, 元信息)`。

    **为什么用 `parse/doc2md.py`，而不是自研的 FIB/CLX 读取或"转 docx 再让 docling 解"**：

    1. 标题来自**真实样式**：doc2md 解 STSH 样式表与 PAPX 的 `sprmPIstd`（`.doc`）、
       `w:pStyle` / `w:outlineLvl`（`.docx`），`标题 N` / `Heading N` 直接映射成
       `#`×N。先前自研路径没有样式信息，只能拿正文编号（`一、` / `1、`）反推标题：
       保真度只能报 `inferred`，而且必然误判 —— 实测把"1、流程图"这种图题也抬成了标题。
    2. 表格行边界来自 PAPX 的行尾列定义（`sprmTDefTable`）与 `w:tr`/`w:tc`，合并单元格
       显式标记，而不是从单元格标记 `\x07` 计数反推。
    3. **嵌套表格压平成一行**（`序号 ｜ 支持减免的场景 ｜ 需提供的资料`），并且留在它
       所属的那个单元格里。"转 docx 再让 docling 解析"做不到这点：docling 会把嵌套表
       抽成独立的表，"5501 借呗"与那张材料清单的从属关系就丢了。
    4. 目录（Word 的 TOC 域及其结果）整块丢弃，不会再产生"假节"。
    5. 两种格式共用同一套样式/编号/渲染逻辑，不存在"docx 走 A、doc 走 B"两套行为。

    图片：`.doc` 取 OLE `Data` 流里那张 PNG（这批文档就是流程图）；`.docx` 取
    `a:blip` / `v:imagedata` 引用的 `word/media` 内容。只保留能直接读的位图
    （PNG/JPEG/GIF/WebP/BMP），WMF/EMF 记进 `image_unsupported` **但不生成占位符** ——
    指向一个读不出来的文件比没有链接更糟。
    """
    from . import doc2md
    from ..config import DEFAULT_CONFIG

    if first_para_guard is None:
        first_para_guard = bool(DEFAULT_CONFIG.heading_first_para_guard)
    fill_merged = True          # 合并续格写 `（同上）`/`（同左）`，别留成空格子
    is_docx = doc2md._is_docx(path)
    wmf_emf = 0
    try:
        if is_docx:
            blocks, raw_images = doc2md.docx_blocks(str(path))
            for blk in blocks:
                if blk["kind"] == "table":
                    blk["rows"] = doc2md.rows_to_text(blk["rows"], fill_merged)
            text = doc2md.render_markdown(blocks, "FIGURE",
                                          first_para_guard=first_para_guard)
        else:
            doc = doc2md.Doc(str(path))
            blocks = doc2md._normalise_doc_blocks(doc, fill_merged)
            png = doc.png()
            raw_images = [png] if png else []
            if not png:
                # 没有 PNG 时如实记下"里面有图但读不出来"（这批里有文档只嵌了 WMF
                # 流程图），否则 meta 里 `image_count=0` 会被当成"这文档没图"。
                blob = doc.data_stream or b""
                wmf_emf = blob.count(b"\xd7\xcd\xc6\x9a") + blob.count(b" EMF")
            text = doc2md.render_markdown(blocks, "FIGURE" if png else None,
                                          legacy_png=True,
                                          first_para_guard=first_para_guard)
    except ToolFailure:
        raise
    except Exception as exc:                       # noqa: BLE001
        # 坏文件不能变成"看起来解析成功但内容为空"的文档：一律当成解析失败。
        raise fail(code=ToolErrorCode.PARSE_FAILED,
                   message=f"doc2md extraction failed: {type(exc).__name__}: {exc}",
                   detail={"path": str(path)})

    images: list[bytes] = []
    unsupported: list[str] = ["wmf_emf"] * wmf_emf
    for blob in raw_images:
        if not blob:
            continue
        if _image_format(blob):
            images.append(blob)
        else:
            unsupported.append("wmf_emf" if blob[:4] in (b"\xd7\xcd\xc6\x9a",
                                                         b"\x01\x00\x00\x00")
                               else "unknown")

    # 占位符按出现顺序编号：`![图1](FIGURE)`、`![图2](FIGURE)`…
    counter = [0]

    def _number(_m: re.Match[str]) -> str:
        counter[0] += 1
        return f"![图{counter[0]}](FIGURE)"

    text = re.sub(r"!\[流程图\]\(<[^>]*>\)", _number, text)
    # 引用数超过可用图片数（doc2md 只为第一张位图写文件）时，多余的占位符去掉，
    # 免得正文引用了不存在的媒体。
    while counter[0] > len(images):
        text = text.replace(f"![图{counter[0]}](FIGURE)", "", 1)
        counter[0] -= 1

    if not text.strip():
        raise fail(code=ToolErrorCode.PARSE_FAILED,
                   message="Word document produced no text (encrypted / corrupted / "
                           "empty)",
                   detail={"path": str(path)})
    meta = {"image_unsupported": unsupported, "table_fill_merged": fill_merged,
            "word_format": "docx" if is_docx else "doc"}
    return text, images, meta


def _store_images(images: list[bytes], media_dir: str | Path | None,
                  method: str, unsupported: list[str]) -> dict[str, Any]:
    """把 Word 里挖出来的图片落到媒体目录，返回 sidecar 需要的元数据。"""
    import hashlib

    files: list[str] = []
    shas: list[str] = []
    fmts: list[str] = []
    sizes: list[int] = []
    for i, payload in enumerate(images, start=1):
        sha = hashlib.sha256(payload).hexdigest()
        fmt = _image_format(payload) or "bin"
        shas.append(sha)
        fmts.append(fmt)
        sizes.append(len(payload))
        if media_dir is not None:
            out_dir = Path(media_dir) / "media"
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"fig{i:04d}.{fmt}"
            target.write_bytes(payload)
            files.append(str(target))
    return {"image_count": len(images), "image_formats": fmts,
            "image_sha256": shas, "image_sizes": sizes, "image_files": files,
            "image_carve_method": method, "image_unsupported": unsupported}


def _parse_word(path: Path, doc_type: str, *,
                media_dir: str | Path | None = None,
                image_text: dict[str, str] | None = None) -> ParsedDocument:
    """`.doc` / `.docx` 共用的一条路径：doc2md → markdown → 四件套。

    标题读的是 Word 样式，所以**不做编号推断**；唯一的例外是整篇都没有样式标题的
    老文件 —— 那时退回 `1、` 编号链识别（`parse/headings.py`，与 `.md` 语料同一套判据）。
    """
    from ..config import DEFAULT_CONFIG

    first_para_guard = bool(DEFAULT_CONFIG.heading_first_para_guard)
    cn_chain = bool(DEFAULT_CONFIG.heading_cn_chain)
    text, images, ext = _word_markdown(path, first_para_guard=first_para_guard)
    img_meta = _store_images(images, media_dir,
                             "docx_word_media" if ext["word_format"] == "docx"
                             else "ole_data_stream", ext["image_unsupported"])
    content_md, blocks = _blocks_from_markdown(text)

    style_headings = [b for b in blocks if b.kind == "heading"]
    chain_records: list[Any] = []
    inferred_heads: dict[int, int] = {}
    families = ("arabic", "cn") if cn_chain else ("arabic",)
    if len(style_headings) <= 1:
        lines = text.split("\n")
        candidates = [i for i, ln in enumerate(lines)
                      if ln.strip() and not ln.startswith(("#", "|", "!"))]
        approved, chain_records = classify_numbered_chains(
            [lines[i].strip() for i in candidates], families=families)
        # approved 给的是**层级**（`一、`→1，`1、`→2），不再在这里写死 2
        inferred_heads = {candidates[k]: lvl for k, lvl in approved.items()}
        if inferred_heads:
            content_md, blocks = _blocks_from_markdown(text, line_headings=inferred_heads)

    table_blocks = [b for b in blocks if b.kind == "table"]
    # `.docx` 的合并是 `w:vMerge`/`w:gridSpan` 直译；`.doc` 的纵向合并是 doc2md 从
    # "该格为空且同列上方有值"推断的（这批文件的 TC80 标记不规范，读不到）——
    # 语料上与对应 `.docx` 逐格一致，但性质上是推断，所以保真度照实降一档。
    fidelity = ("docx_gridspan_vmerge" if ext["word_format"] == "docx"
                else "inferred_vmerge")
    tables = []
    for i, blk in enumerate(table_blocks, start=1):
        tid = f"TABLE-{i}"
        blk.meta["table_id"] = tid
        rows = [ln for ln in blk.text.splitlines() if ln.startswith("|")]
        tables.append({"id": tid, "format": "markdown", "fidelity": fidelity,
                       "rows": max(0, len(rows) - 2),
                       "cols": rows[0].count("|") - 1 if rows else 0})
    heading_count = len([b for b in blocks if b.kind == "heading"])
    # 计数口径是**被认成标题的段数**（不是链数）：`arabic_chain` 层级为 2，
    # `cn_chain` 层级为 1，与 `line_headings` 一一对应。
    arabic_n = sum(1 for lvl in inferred_heads.values() if lvl == 2)
    cn_n = sum(1 for lvl in inferred_heads.values() if lvl == 1)
    if len(style_headings) > 1:
        source = "word_styles"
    elif cn_chain and cn_n and arabic_n:
        source = "cn_chain+arabic_chain"
    elif arabic_n:
        source = "arabic_chain"
    elif cn_n:
        source = "cn_chain"
    elif heading_count:
        source = "word_title_only"
    else:
        source = "none"
    doc = ParsedDocument(
        doc_id=path.stem,
        source_path=str(path),
        doc_type=doc_type,
        content_md=content_md,
        blocks=blocks,
        sidecar={"tables": tables, "images": _images_of(img_meta)},
        parse_meta={
            "parse_route": "L0",
            "parser": "doc2md",
            "parser_version": "1.0.0",
            "word_format": ext["word_format"],
            "heading_count": heading_count,
            "heading_source": source,
            "inferred_heading_count": (0 if source == "word_styles" else heading_count),
            "arabic_chain_heading_count": arabic_n,
            "cn_chain_heading_count": cn_n,
            "heading_counts_by_source": {
                "word_styles": len(style_headings),
                "arabic_chain": arabic_n,
                "cn_chain": cn_n},
            "heading_rules": {"first_para_guard": first_para_guard,
                              "cn_chain": cn_chain},
            "heading_source_effective": source,
            "heading_confidence": (HEADING_CONFIDENCE["cn_numbering"]
                                   if source == "word_styles"
                                   else HEADING_CONFIDENCE.get(source, 0.0)),
            "heading_chains": [r.to_dict() for r in chain_records],
            # 标题来自样式表 ⇒ 不是猜的。
            "heading_fidelity": "high" if source == "word_styles" else (
                "inferred" if (arabic_n or cn_n) else "low"),
            "ocr_char_ratio": 0.0,
            "reading_order_confidence": 1.0,
            "table_count": len(tables),
            "table_rows": sum(t["rows"] for t in tables),
            "table_fidelity": fidelity,
            "table_fill_merged": ext["table_fill_merged"],
            "table_merged_cells_filled": sum(
                ln.count("（同上）") + ln.count("（同左）")
                for b in table_blocks for ln in b.text.splitlines()),
            "generated_char_ratio": 0.0,
            **img_meta,
            "figure_refs_in_text": content_md.count("![图"),
        },
    )
    if image_text:
        # 图片内容进正文（默认不进）。生成区间写进 `parse_meta.generated_spans`，
        # 下游锚定校验据此拒绝"锚定生成内容"。
        from .image_text import inject_image_text

        inject_image_text(doc, image_text)
    doc.validate()
    return doc


def parse_doc(path: str | Path, *, media_dir: str | Path | None = None,
              image_text: dict[str, str] | None = None) -> ParsedDocument:
    """Word 97-2003（`.doc`，OLE2 二进制）：doc2md 直读 FIB/CLX/PAPX/STSH。"""
    return _parse_word(Path(path), "doc", media_dir=media_dir, image_text=image_text)


def parse_docx(path: str | Path, *, media_dir: str | Path | None = None,
               image_text: dict[str, str] | None = None) -> ParsedDocument:
    """Word 2007+（`.docx`，zip + OOXML）：同样走 doc2md，与 `.doc` 共用一套逻辑。"""
    return _parse_word(Path(path), "docx", media_dir=media_dir, image_text=image_text)


_VLM_MARKER = "【图片内容·VLM转录·非原文·不可锚定】"
# **必须认全标记**（`【图片内容·VLM转录·非原文·不可锚定】`），不能只认 `【图片内容`：
# 正文里本来就可能有一句以 `【图片内容】` 开头的行内提示，把它当转录会误合块。
_VLM_MARKER_LINE = re.compile(r"^\s*【\s*图片内容\s*[·・]\s*VLM\s*转录")
# 转录段的收尾判据：新标题（`#`）/ 表格行 / 中文序号标签（`2、执行/判断标准`）。
# 转录块自己的编号是 `1. `` 2. ` 这种 ASCII 点号，不会命中这里 —— 所以不会把
# 转录从中间切开。
_GEN_BREAK = re.compile(r"^\s*(?:#{1,6}\s|\||\d{1,2}\s*、|[一二三四五六七八九十]+\s*、)")


def _blocks_from_markdown(text: str,
                          line_headings: dict[int, int] | None = None,
                          ) -> tuple[str, list[Block]]:
    """Markdown → (content_md, blocks)。`.md` 输入与 doc2md 的产物共用这一套。

    连续 `|` 行必须合成**一个** table 块：按行拆分时表格会变成 N 个 paragraph 块，
    而 `MdBuilder` 在块之间插空行 —— 产出的 Markdown 里表格行被空行隔开，表格语法
    就坏了（列头与分隔行不再构成一张表），chunk 层的表格原子保护也随之失效。

    `line_headings` 给"没有样式标题"的文档兜底：行号 → 级别，那些行当标题。

    **VLM 转录段的往返还原**：`inject_image_text` 往正文里注入的转录是以
    `【图片内容·VLM转录·非原文·不可锚定】` 开头、**整段一个原子块**的。这份 md 如果
    再被当文本上传（我们自己的基线 md 就是这个形态），逐行成块会让转录里的
    `1. `标题`：…` / `2. `节点/方框`：` 变成"编号块"，把编号伪标题规则整节毒掉
    （实测：同一篇文档，`.doc` 走注入能切出 `2、执行/判断标准`，`.md` 重传却切不出来，
    k 从 6 掉到 5）。这里把标记之后到下一个"标题/表格/中文序号标签"之前的行重新
    合回一个块，并标 `meta.generated`，让文本输入与文档输入的行为对齐。
    """
    builder = MdBuilder()
    table_rows: list[str] = []
    gen_rows: list[str] = []

    def _flush_table() -> None:
        if table_rows:
            builder.add(Block(kind="table", text="\n".join(table_rows)))
            table_rows.clear()

    def _flush_generated() -> None:
        if gen_rows:
            builder.add(Block(kind="image_text", text="\n".join(gen_rows).strip("\n"),
                              meta={"generated": True,
                                    "marker": _VLM_MARKER}))
            gen_rows.clear()

    for idx, line in enumerate(text.splitlines()):
        if gen_rows:
            # 转录段内部允许空行（原注入块的文本里就有），遇到"新单元"才收尾。
            if _GEN_BREAK.match(line):
                _flush_generated()
            else:
                gen_rows.append(line.rstrip())
                continue
        if not line.strip():
            _flush_table()
            continue
        if _VLM_MARKER_LINE.match(line):
            _flush_table()
            gen_rows.append(line.strip())
            continue
        if re.match(r"^\s*\|", line):
            table_rows.append(line.rstrip())
            continue
        _flush_table()
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            builder.add(Block(kind="heading", text=m.group(2).strip(),
                              level=len(m.group(1))))
        elif line_headings and idx in line_headings:
            builder.add(Block(kind="heading", text=line.strip(),
                              level=line_headings[idx],
                              meta={"heading_source": "arabic_chain",
                                    "heading_confidence":
                                        HEADING_CONFIDENCE["arabic_chain"]}))
        else:
            builder.add(Block(kind="paragraph", text=line.strip()))
    _flush_table()
    _flush_generated()
    return builder.text, builder.blocks


def parse_text(path: str | Path) -> ParsedDocument:
    """只读**纯文本**。

    这里必须拒绝非文本文件：`read_text(errors="replace")` 会把 docx/pdf 的二进制
    当文本读进来，产出一个**看似正常**的 ParsedDocument（实测 29580 字节的 docx 变成
    28195 字符乱码、2 个块、meta 全 None）。静默的垃圾比报错危险得多 ——
    它会一路流到切分和打分，而所有下游指标都看不出它是垃圾。
    """
    path = Path(path)
    kind = detect_type(path)
    if kind == "unknown":
        raise fail(code=ToolErrorCode.UNSUPPORTED,
                   message=f"cannot parse {path.name}: unrecognised extension "
                           f"{path.suffix!r}",
                   detail={"suffix": path.suffix})
    if kind != "text":
        raise fail(code=ToolErrorCode.UNSUPPORTED,
                   message=f"parse_text only reads plain text; {path.name} is "
                           f"detected as {kind!r}. Use parse_native() to dispatch.",
                   detail={"detected": kind, "suffix": path.suffix})
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in {".md", ".markdown"}:
        content, blocks = _blocks_from_markdown(text)
    else:
        builder = MdBuilder()
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                builder.add(Block(kind="paragraph", text=para))
        content = builder.text
        blocks = builder.blocks

    # 重上传的 md 里如果带着 VLM 转录块，它的区间要能被下游看见（溯源要标"非原文"）
    generated = [{"start": int(b.deco_start or b.start), "end": int(b.end),
                  "ref": None, "kind": "image_text", "is_generated": True,
                  "marker": _VLM_MARKER}
                 for b in blocks if b.kind == "image_text"]

    doc = ParsedDocument(
        doc_id=path.stem, source_path=str(path), doc_type="text",
        content_md=content, blocks=blocks, sidecar={},
        parse_meta={
            "generated_spans": generated,
            "parse_route": "L0", "parser": "plain",
            "parser_version": "0.1.0",
            "heading_fidelity": ("high" if any(b.kind == "heading" for b in blocks)
                                 else "low"),
            # `heading_source` 决定下游**能不能做原子性判定**（分区完整性靠它）。
            # 之前 md/txt 路径不写这个键，于是 `atomicity_available=False`，
            # 「块里混了两个章节」这件事量不出来 —— 明明 `#` 标题就在文本里。
            "heading_source": ("markdown" if any(b.kind == "heading" for b in blocks)
                               else "none"),
            "ocr_char_ratio": 0.0, "reading_order_confidence": 1.0,
            "generated_char_ratio": (sum(g["end"] - g["start"] for g in generated)
                                     / max(1, len(content))),
        },
    )
    doc.validate()
    return doc


def parse_html(path: str | Path) -> ParsedDocument:
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style|nav|footer)[^>]*>.*?</\1>", " ", raw)

    builder = MdBuilder()
    for m in re.finditer(r"(?is)<h([1-6])[^>]*>(.*?)</h\1>|<p[^>]*>(.*?)</p>", raw):
        if m.group(1):
            text = html_mod.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
            if text:
                builder.add(Block(kind="heading", text=text, level=int(m.group(1))))
        else:
            text = html_mod.unescape(re.sub(r"<[^>]+>", "", m.group(3) or "")).strip()
            if text:
                builder.add(Block(kind="paragraph", text=text))

    doc = ParsedDocument(
        doc_id=path.stem, source_path=str(path), doc_type="html",
        content_md=builder.text, blocks=builder.blocks, sidecar={},
        parse_meta={
            "parse_route": "L0", "parser": "regex_html",
            "parser_version": "0.1.0",
            "heading_fidelity": ("high" if any(b.kind == "heading" for b in builder.blocks)
                                 else "low"),
            "ocr_char_ratio": 0.0, "reading_order_confidence": 0.9,
            "generated_char_ratio": 0.0,
        },
    )
    doc.validate()
    return doc


def parse_native(path: str | Path) -> ParsedDocument:
    """Dispatch to the right L0/L1 reader by extension."""
    kind = detect_type(path)
    if kind == "docx":
        return parse_docx(path)
    if kind == "doc":
        return parse_doc(path)
    if kind == "pdf":
        return parse_pdf(path)
    if kind == "text":
        return parse_text(path)
    if kind == "html":
        return parse_html(path)
    if kind in {"image", "excel"}:
        raise fail(
            code=ToolErrorCode.UNSUPPORTED,
            message=f"{kind} needs the VLM route (L3), not the native text layer",
            detail={"path": str(path), "detected": kind},
        )
    raise fail(code=ToolErrorCode.UNSUPPORTED,
                    message=f"unsupported file type: {Path(path).suffix}",
                    detail={"path": str(path)})


def _images_of(ext_meta: dict[str, Any]) -> list[dict[str, Any]]:
    """`.doc` 内嵌图片的 sidecar 条目（不含字节，只留可追溯信息）。

    `placeholder` 与正文里的占位符一一对应，`sha256` 让"这张图是从文档里挖出来的"
    可复核（挖图是签名启发式，不是 plcfbteChpx 解析，必须留证据）。
    """
    out: list[dict[str, Any]] = []
    files = ext_meta.get("image_files") or []
    shas = ext_meta.get("image_sha256") or []
    for idx, ref in enumerate(files, start=1):
        out.append({"ref": f"fig{idx:04d}",
                    "format": ref.rsplit(".", 1)[-1],
                    "path": ref,
                    "sha256": shas[idx - 1] if idx - 1 < len(shas) else None,
                    "placeholder": f"![图{idx}](FIGURE)",
                    # 正文里只有占位符；描述（若有）是 L3 VLM 生成，见
                    # describe_doc_images()：那条路径必须写 is_generated=True。
                    "is_generated": False})
    return out