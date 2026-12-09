"""Parsing-layer tools.

Every capability of §2.2 is registered here as a Tool so that:
  * the v0 pipeline calls them from deterministic code;
  * a future agent harness calls the SAME tools via function calling.

Tool naming: `parse_*`. Tags: `parse`, plus `vlm` / `native` / `gate`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.tool import Tool, ToolRegistry, tool
from ..core.types import (
    Cost, CostClass, Provenance, SideEffect, ToolError, ToolErrorCode, ToolFailure,
    ToolResult, fail,
)
from ..config import DEFAULT_CONFIG
from . import textlayer, vlm
from .base import ParsedDocument


def _doc_result(doc: ParsedDocument, tool_name: str, *, extra: dict[str, Any] | None = None,
                cached: bool = False) -> ToolResult:
    return ToolResult(
        ok=True,
        data={"document": doc.to_delivery(), **(extra or {})},
        provenance=Provenance(spans=doc.spans(tool_name)),
        cached=cached,
    )


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #


@tool(
    name="parse_detect",
    description="识别文档类型并给出建议解析路线（L0/L2/L3）。不读全文，只做轻量探测。",
    params={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "本地文件路径"}},
        "required": ["path"],
    },
    returns="document_type, suggested_route, reason",
    tags=["parse", "native"],
    deterministic=True,
)
def _parse_detect(ctx: Any, path: str) -> ToolResult:
    p = Path(path)
    if not p.exists():
        return ToolResult(ok=False, tool="parse_detect", error=ToolError(
            code=ToolErrorCode.NOT_FOUND, message=f"file not found: {path}"))
    kind = textlayer.detect_type(p)
    route, reason = {
        "docx": ("L0", "ooxml 有结构化文本层"),
        # `.doc`（Word 97-2003）正文靠 piece table 提，样式/表格结构只能反推：
        # 路由仍是 L0（不调模型），但保真度标 inferred。
        "doc": ("L0", "Word97 piece table 提正文；表格结构由单元格标记反推"),
        "html": ("L0", "DOM 结构完整"),
        "text": ("L0", "已是纯文本/Markdown"),
        "pdf": ("L0", "先试文本层；无文本层再自动切 L3"),
        "image": ("L3", "纯图片必须走 VLM 整页转 MD"),
        "excel": ("L1", "需要单元格结构解析（v0 未实现）"),
    }.get(kind, ("L3", "类型未知，交 VLM 兜底"))
    return ToolResult(ok=True, tool="parse_detect",
                      data={"path": str(p), "document_type": kind,
                            "suggested_route": route, "reason": reason})


# --------------------------------------------------------------------------- #
# native text layer
# --------------------------------------------------------------------------- #


@tool(
    name="parse_native",
    description=("L0/L1 原生文本层解析：docx/pdf/doc/md/txt/html 直接抽取正文与结构，"
                 "不调用任何模型。`.doc`（OLE2/Word97）由 piece table 提正文，"
                 "表格结构从单元格标记反推（fidelity=inferred）。"),
    params={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    returns="document（四件套：content_md / span_map / sidecar / parse_meta）",
    tags=["parse", "native"],
    deterministic=True,
    idempotent=True,
)
def _parse_native(ctx: Any, path: str) -> ToolResult:
    try:
        doc = textlayer.parse_native(path)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="parse_native", error=exc.error)
    except Exception as exc:
        return ToolResult(ok=False, tool="parse_native", error=ToolError(
            code=ToolErrorCode.PARSE_FAILED, message=repr(exc)))
    return _doc_result(doc, "parse_native")


# --------------------------------------------------------------------------- #
# VLM route
# --------------------------------------------------------------------------- #


@tool(
    name="parse_vlm_page",
    description="L3：用本地 VLM 把单页图像逐字转录成 Markdown（表格/公式/层级一次到位）。只转录不解释。",
    params={
        "type": "object",
        "properties": {
            "image_path": {"type": "string", "description": "页面图像路径（PNG/JPG）"},
            "pdf_path": {"type": "string", "description": "或给 PDF 路径 + page_index"},
            "page_index": {"type": "integer", "description": "0 起的页序号，配合 pdf_path"},
            "dpi": {"type": "integer", "default": 200},
        },
    },
    returns="md, page_index, is_generated=false",
    max_tokens_per_call=6000,
    cost=CostClass.GPU,
    tags=["parse", "vlm"],
    deterministic=False,
    idempotent=False,
)
def _parse_vlm_page(ctx: Any, image_path: str | None = None,
                    pdf_path: str | None = None,
                    page_index: int = 0, dpi: int = 200) -> ToolResult:
    from ..llm.client import image_from_pdf_page

    endpoint = ctx.state.get("vlm_endpoint") or DEFAULT_CONFIG.vlm
    try:
        if pdf_path:
            image = image_from_pdf_page(pdf_path, page_index, dpi=dpi)
        elif image_path:
            image = Path(image_path).read_bytes()
        else:
            return ToolResult(ok=False, tool="parse_vlm_page", error=ToolError(
                code=ToolErrorCode.INVALID_ARGS,
                message="need image_path or (pdf_path, page_index)"))
        out = vlm.page_to_md(ctx.llm, [image], endpoint=endpoint)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="parse_vlm_page", error=exc.error)
    except Exception as exc:
        return ToolResult(ok=False, tool="parse_vlm_page", error=ToolError(
            code=ToolErrorCode.MODEL_ERROR, message=repr(exc), retryable=True))

    return ToolResult(
        ok=True,
        data={"md": out["md"], "page_index": page_index, **out["meta"]},
        cost=out["cost"],
        trace={"vlm_endpoint": getattr(endpoint, "base_url", "")},
    )


@tool(
    name="vlm_probe",
    description="VLM 端点自检：读 /v1/models 的 root 字段并发一张探针图，确认真的是多模态端点（防止端口标签错位）。",
    params={"type": "object", "properties": {}},
    returns="reachable, served_id, actual_root, vision.ok",
    max_tokens_per_call=500,
    cost=CostClass.GPU,
    tags=["parse", "vlm", "gate"],
    deterministic=False,
    idempotent=False,
)
def _vlm_probe(ctx: Any) -> ToolResult:
    from ..llm.probe import probe_endpoint

    endpoint = ctx.state.get("vlm_endpoint") or DEFAULT_CONFIG.vlm
    info = probe_endpoint(endpoint, check_vision=True)
    ok = bool(info.get("reachable")) and bool((info.get("vision") or {}).get("ok"))
    if ok:
        # remember where the real VLM lives so later tools skip re-probing
        ctx.state["vlm_endpoint"] = endpoint
    return ToolResult(ok=ok, data=info, error=None if ok else ToolError(
        code=ToolErrorCode.UNSUPPORTED,
        message="endpoint is not a working multimodal endpoint",
        detail=info))


# --------------------------------------------------------------------------- #
# orchestrator
# --------------------------------------------------------------------------- #


@tool(
    name="parse_document",
    description=(
        "解析编排：自动选路。docx/doc/md/txt/html->L0；pdf 先试文本层，无可读文本则逐页走 L3 VLM；"
        "图片直接走 L3。返回四件套并落站点快照。"
    ),
    params={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "max_pages": {"type": "integer", "default": 200,
                          "description": "L3 逐页转录的页数上限（成本斩杀线）"},
            "allow_vlm": {"type": "boolean", "default": True},
        },
        "required": ["path"],
    },
    returns="document, route_trace",
    max_tokens_per_call=250000,
    cost=CostClass.GPU,
    side_effect=SideEffect.CACHE_WRITE,
    tags=["parse", "orchestrator"],
    deterministic=False,
    idempotent=True,
)
def _parse_document(ctx: Any, path: str, max_pages: int = 200,
                    allow_vlm: bool = True) -> ToolResult:
    from ..llm.client import image_from_pdf_page

    p = Path(path)
    kind = textlayer.detect_type(p)
    route_trace: list[dict[str, Any]] = []
    cost = None

    # --- image: straight to L3 -------------------------------------------- #
    if kind == "image":
        if not allow_vlm:
            return ToolResult(ok=False, tool="parse_document", error=ToolError(
                code=ToolErrorCode.UNSUPPORTED, message="image requires VLM but allow_vlm=False"))
        endpoint = ctx.state.get("vlm_endpoint") or DEFAULT_CONFIG.vlm
        out = vlm.page_to_md(ctx.llm, [p.read_bytes()], endpoint=endpoint)
        doc = ParsedDocument(
            doc_id=p.stem, source_path=str(p), doc_type="image",
            content_md=out["md"], blocks=[], sidecar={"figures": []},
            parse_meta={"parse_route": "L3", "parser": "vlm",
                        "needs_ocr": False, "ocr_char_ratio": 1.0,
                        "reading_order_confidence": 0.9,
                        "generated_char_ratio": 0.0,
                        "is_generated": False},
        )
        return ToolResult(ok=True, data={"document": doc.to_delivery(),
                                         "route_trace": [{"route": "L3", "pages": 1}]},
                          cost=out["cost"], tool="parse_document")

    # --- native route ------------------------------------------------------ #
    try:
        doc = textlayer.parse_native(p)
    except ToolFailure as exc:
        return ToolResult(ok=False, tool="parse_document", error=exc.error)
    route_trace.append({"route": doc.parse_meta.get("parse_route"),
                        "chars": doc.char_count})

    if kind == "pdf" and doc.parse_meta.get("needs_ocr"):
        if not allow_vlm:
            return ToolResult(ok=False, tool="parse_document", error=ToolError(
                code=ToolErrorCode.PARSE_FAILED,
                message="pdf has no text layer and allow_vlm=False",
                detail=doc.parse_meta))
        # --- escalate to L3, page by page ---------------------------------- #
        endpoint = ctx.state.get("vlm_endpoint") or DEFAULT_CONFIG.vlm
        import pymupdf

        with pymupdf.open(str(p)) as pdf:
            page_total = len(pdf)
        page_total = min(page_total, max_pages)
        md_parts: list[str] = []
        for idx in range(page_total):
            img = image_from_pdf_page(str(p), idx, dpi=DEFAULT_CONFIG.vlm_dpi)
            out = vlm.page_to_md(ctx.llm, [img], endpoint=endpoint)
            md_parts.append(out["md"])
            if cost is None:
                cost = out["cost"]
            else:
                cost = cost + out["cost"]

        from .base import Block, MdBuilder
        builder = MdBuilder()
        for idx, md in enumerate(md_parts):
            for para in md.split("\n\n"):
                if para.strip():
                    builder.add(Block(kind="paragraph", text=para.strip(),
                                      orig_page=idx))
        doc = ParsedDocument(
            doc_id=p.stem, source_path=str(p), doc_type="pdf",
            content_md=builder.text, blocks=builder.blocks,
            sidecar={"tables": [], "figures": []},
            parse_meta={"parse_route": "L3", "parser": "vlm",
                        "page_count": page_total, "needs_ocr": False,
                        "ocr_char_ratio": 1.0,
                        "reading_order_confidence": 0.9,
                        "generated_char_ratio": 0.0,
                        "truncated": page_total < len(md_parts)},
        )
        route_trace.append({"route": "L3", "pages": page_total})

    # --- the anti-silent-failure gate -------------------------------------- #
    try:
        doc.require_text(DEFAULT_CONFIG.min_parse_chars)
    except ToolFailure as exc:
        ctx.snapshot.write("parse_failed", {"path": str(p), "meta": doc.parse_meta})
        return ToolResult(ok=False, tool="parse_document", error=exc.error)

    ctx.snapshot.write("parsed", doc.to_delivery())
    ctx.state["document"] = doc
    return ToolResult(ok=True, tool="parse_document", cost=cost or Cost(),
                      data={"document": doc.to_delivery(), "route_trace": route_trace},
                      provenance=Provenance(spans=doc.spans("parse_document")))


def register(registry: ToolRegistry) -> None:
    for cls in (
        _parse_detect, _parse_native, _parse_vlm_page, _vlm_probe, _parse_document,
    ):
        registry.register(cls())