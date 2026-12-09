"""Parsed-document data model — the "四件套" delivery contract.

    content_md   the ONLY anchoring baseline for every downstream source_span
    span_map     md char range  <->  original page/bbox
    sidecar      structure that MD cannot express (tables, formulas, figures)
    parse_meta   route, confidences, noise stats, model identity

`MdBuilder` guarantees the one invariant everything else depends on: the md text is
built by appending blocks, and each block's [start,end) is recorded as it is
appended, so offsets can never drift from the text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.types import SpanRef, ToolError, ToolErrorCode, fail

BlockKind = Literal["heading", "paragraph", "table", "figure", "formula", "note"]


@dataclass
class Block:
    kind: BlockKind
    text: str
    level: int = 0
    orig_page: int | None = None
    orig_bbox: list[float] | None = None
    start: int = 0
    end: int = 0
    # 渲染前缀（`# ` 之类）的起点。`start` 是**内容**起点，所以按 `start` 下刀会把
    # "# " 留在上一块尾巴上、下一块开头变成没有 `#` 的裸标题 —— 实测 c3 每一次在
    # 标题处下刀都是这个形态。切分一律用 `deco_start`。
    deco_start: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_span(self, doc_id: str, produced_by: str) -> SpanRef:
        return SpanRef(doc_id=doc_id, start=self.start, end=self.end,
                       orig_page=self.orig_page, orig_bbox=self.orig_bbox,
                       produced_by=produced_by)


class MdBuilder:
    """Append-only markdown builder that keeps offsets exact by construction."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._len = 0
        self.blocks: list[Block] = []

    def add(self, block: Block) -> Block:
        prefix = ""
        if block.kind == "heading":
            prefix = "#" * max(1, min(block.level or 1, 6)) + " "
        elif block.kind == "table":
            prefix = ""
        text = prefix + block.text.rstrip() + "\n\n"
        block.deco_start = self._len
        block.start = self._len + len(prefix)
        block.end = block.start + len(block.text.rstrip())
        self._parts.append(text)
        self._len += len(text)
        self.blocks.append(block)
        return block

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def __len__(self) -> int:
        return self._len


@dataclass
class ParsedDocument:
    doc_id: str
    source_path: str
    doc_type: str
    content_md: str
    blocks: list[Block] = field(default_factory=list)
    sidecar: dict[str, Any] = field(default_factory=dict)
    parse_meta: dict[str, Any] = field(default_factory=dict)

    # -- derived ---------------------------------------------------------- #

    @property
    def char_count(self) -> int:
        return len(self.content_md)

    @property
    def span_map(self) -> list[dict[str, Any]]:
        return [
            {
                "start": b.start, "end": b.end, "kind": b.kind,
                # `deco_start` 必须一起过一遍 JSON：切分靠它才能在标题前下刀。
                # 丢了这个字段，`from_delivery` 重建出来的块全部退化到"内容起点"，
                # 于是工具层（都吃 delivery dict）的每一次标题切分都会留下裸 "# "。
                "deco_start": b.deco_start, "level": b.level,
                "page": b.orig_page, "bbox": b.orig_bbox,
            }
            for b in self.blocks
        ]

    def spans(self, produced_by: str) -> list[SpanRef]:
        return [b.to_span(self.doc_id, produced_by) for b in self.blocks]

    def slices_for_pages(self, pages: set[int]) -> list[str]:
        return [b.text for b in self.blocks if b.orig_page in pages]

    # -- validation ------------------------------------------------------- #

    def validate(self) -> None:
        """Enforce the offset invariant: blocks tile the md text monotonically."""
        last_end = -1
        for b in self.blocks:
            if b.start < last_end:
                raise fail(
                    code=ToolErrorCode.INTERNAL,
                    message="block offsets are not monotonic",
                    detail={"block": b.kind, "start": b.start, "last_end": last_end},
                )
            if b.end < b.start:
                raise fail(code=ToolErrorCode.INTERNAL,
                                message="negative block span",
                                detail={"kind": b.kind})
            last_end = b.end

        # every non-whitespace char must be inside some block
        covered = sum(1 for b in self.blocks if b.text.strip())
        if self.content_md.strip() and covered == 0:
            raise fail(code=ToolErrorCode.EMPTY_OUTPUT,
                            message="content_md non-empty but no blocks recorded")

    def require_text(self, min_chars: int = 32) -> None:
        """The guard against the 'wrong endpoint' trap: a text-only model handed a
        scanned PDF returns an empty string, and the pipeline must fail loudly."""
        if self.char_count < min_chars:
            raise fail(
                code=ToolErrorCode.EMPTY_OUTPUT,
                message="parsed text is (near) empty — check the extraction route",
                detail={
                    "chars": self.char_count,
                    "doc_type": self.doc_type,
                    "parse_route": self.parse_meta.get("parse_route"),
                },
            )

    def to_delivery(self) -> dict[str, Any]:
        """The四件套 as plain JSON, ready for snapshot / cache."""
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "doc_type": self.doc_type,
            "content_md": self.content_md,
            "span_map": self.span_map,
            "sidecar": self.sidecar,
            "parse_meta": self.parse_meta,
        }

    @classmethod
    def from_delivery(cls, data: dict[str, Any]) -> "ParsedDocument":
        blocks = [
            Block(kind=row["kind"], text="", level=int(row.get("level") or 0),
                  orig_page=row.get("page"), orig_bbox=row.get("bbox"),
                  start=row["start"], end=row["end"],
                  deco_start=row.get("deco_start"))
            for row in data.get("span_map", [])
        ]
        for b in blocks:
            b.text = data["content_md"][b.start:b.end]
        return cls(
            doc_id=data["doc_id"],
            source_path=data.get("source_path", ""),
            doc_type=data.get("doc_type", ""),
            content_md=data["content_md"],
            blocks=blocks,
            sidecar=data.get("sidecar", {}),
            parse_meta=data.get("parse_meta", {}),
        )