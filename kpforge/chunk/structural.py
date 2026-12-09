"""c1_structural — the free baseline candidate.

Pure structural segmentation: never calls a model, never invents a boundary.
Because its boundaries are derived from the unit table by index arithmetic, its
representation is always `id` (offsets computed, zero matching risk) — this is the
concrete instance of the design rule "表示层是能力约束，不是候选维度".

Two invariants it must keep:
  * boundaries are monotonic and cover the whole text (no holes)
  * a block is never split unless it alone exceeds T_max (then split on sentence
    ends, and record that the boundary is not structural)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..parse.base import ParsedDocument

_SENT_END = re.compile(r"[。！？；!?;]|\n")


def estimate_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate.

    CJK characters ~1 token each; latin words ~1.3 tokens. Deliberately
    conservative (rounds up) because this number guards a context/economic limit,
    not a display.
    """
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = len(re.findall(r"[A-Za-z0-9_]+", text))
    other = max(0, len(text) - cjk)
    return int(cjk * 1.05 + latin * 1.35 + other * 0.25) + 1


@dataclass
class Chunk:
    chunk_id: int
    start: int
    end: int
    text: str
    unit_from: int
    unit_to: int
    # "structural" when the boundary came from a unit edge, "oversize_split" when
    # a single unit had to be cut (a known quality risk, tracked in metrics)
    boundary_kind: str = "structural"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "start": self.start, "end": self.end,
            "text": self.text,
            "unit_from": self.unit_from, "unit_to": self.unit_to,
            "boundary_kind": self.boundary_kind,
            "tokens": estimate_tokens(self.text),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Partition":
        """Rebuild a partition handed back to us as JSON (tool boundary)."""
        return cls(
            candidate=str(data.get("candidate") or "unknown"),
            representation=str(data.get("representation") or "id"),
            chunks=[Chunk.from_dict(c) for c in (data.get("chunks") or [])],
            meta=dict(data.get("meta") or {}),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=int(data.get("chunk_id") or 0),
            start=int(data.get("start") or 0),
            end=int(data.get("end") or 0),
            text=str(data.get("text") or ""),
            unit_from=int(data.get("unit_from") or 0),
            unit_to=int(data.get("unit_to") or 0),
            boundary_kind=str(data.get("boundary_kind") or "structural"),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class Partition:
    candidate: str
    representation: str
    chunks: list[Chunk]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def token_limit(self) -> int | None:
        """候选**自己的** T_max。

        超长惩罚必须按这个算。以前 `chunk_score` 把请求里那一个 token_limit
        套给所有候选，于是 T_max 扫描出来的 5 个候选拿到完全相同的 Pen
        （实测恒为 0.5145），惩罚项彻底失去区分候选的作用。
        """
        got = self.meta.get("token_limit")
        try:
            return int(got) if got is not None else None
        except (TypeError, ValueError):
            return None

    @property
    def k(self) -> int:
        return len(self.chunks)

    def boundaries(self) -> list[int]:
        return [c.start for c in self.chunks[1:]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "representation": self.representation,
            "k": self.k,
            "boundaries": self.boundaries(),
            "chunks": [c.to_dict() for c in self.chunks],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Partition":
        """Rebuild a partition handed back to us as JSON (the tool boundary)."""
        return cls(
            candidate=str(data.get("candidate") or "unknown"),
            representation=str(data.get("representation") or "id"),
            chunks=[Chunk.from_dict(c) for c in (data.get("chunks") or [])],
            meta=dict(data.get("meta") or {}),
        )


def structural_units(doc: ParsedDocument) -> list[dict[str, Any]]:
    """The unit table. A heading starts a new section; paragraphs are units."""
    units: list[dict[str, Any]] = []
    for idx, block in enumerate(doc.blocks):
        deco = block.deco_start if block.deco_start is not None else block.start
        units.append({
            "index": idx,
            "kind": block.kind,
            # `start`/`end` 是**内容**坐标（用于 text 切片与偏移真值）
            "start": block.start,
            "end": block.end,
            # `cut_pos` 是**可下刀**的位置（含 "# " 前缀），切分一律用它
            "cut_pos": deco,
            "text": block.text,
            "level": block.level,
        })
    return units


_TABLE_LINE = re.compile(r"^\s*\|")


def _is_md_table(text: str) -> bool:
    """粗判 Markdown 表格：连续 ≥2 行以 | 开头/结尾。"""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        return False
    return all(_TABLE_LINE.match(l) for l in lines[:2])


_TABLE_LINE = re.compile(r"^\s*\|")
# **必须容忍 `##`/`###`**：原来写成 `^\s*#\s`（只认一级标题），于是二级标题
# 在"孤儿标题"判定里完全隐形 —— 实测 c1@400 把 `## 2、执行/判断标准` 单独留成
# 一个 10 token 的块，那就是孤儿标题，但规则根本没看见它。
_HEAD_LINE = re.compile(r"^\s*#{1,6}\s")


def _prev_nonblank_line(text: str, pos: int) -> tuple[int, int] | None:
    """`pos` 之前最近的**非空行**的 (start, end)；全空则 None。"""
    j = pos
    while j > 0 and text[j - 1] in "\n\r \t":
        j -= 1
    if j <= 0:
        return None
    k = text.rfind("\n", 0, j) + 1
    return (k, j)


def _protected_spans(text: str) -> list[tuple[int, int]]:
    """markdown 表格行组成的连续区间 —— 这些位置**不许下刀**。

    为什么按"行"而不按"整块"判：旧实现只在**整块文本全是表**时才保护
    （`_is_md_table`）。实测 c3 把「四、参考话术」标题与 868 token 的表 glue 成一个
    item，于是块是"标题+表"的混排，保护条件不成立，超长拆分按句末切刀，直接切进表
    的第 5 行 —— 产出一个没有表头的 2 行片段（`cut@2110`），列含义全丢。
    """
    spans: list[tuple[int, int]] = []
    cur: list[int] | None = None
    pos = 0
    for line in text.splitlines(keepends=True):
        hit = _TABLE_LINE.match(line.rstrip("\n")) is not None
        if hit and cur is None:
            cur = [pos, pos + len(line)]
        elif hit:
            cur[1] = pos + len(line)
        elif cur is not None:
            spans.append((cur[0], cur[1]))
            cur = None
        pos += len(line)
    if cur is not None:
        spans.append((cur[0], cur[1]))
    # **标题跟着它的表走**：紧邻表格上方的标题行并入保护区。
    # 否则会出现 8 字符的孤儿块（实测 c3 就产出了 `[1343,1351)` 只有一个
    # "四、参考话术" 的块），而标题+表本来就是一个语义单元。
    absorbed: list[tuple[int, int]] = []
    for (ps, pe) in spans:
        prev = _prev_nonblank_line(text, ps)
        if prev is not None and _HEAD_LINE.match(text[prev[0]:prev[1]]):
            ps = prev[0]
        absorbed.append((ps, pe))
    return absorbed


def _pieces(text: str,
            extra_protect: "list[tuple[int, int]] | None" = None,
            ) -> list[tuple[int, int, bool]]:
    """把文本切成"句子块 + 表格块"的序列，表格块不可分。

    句子块让切点天然落在句末；表格块让切点永不落进表格内部。
    """
    prot = _protected_spans(text)
    if extra_protect:
        prot = sorted(set(prot) | {(a, b) for a, b in extra_protect if b > a})
    pieces: list[tuple[int, int, bool]] = []
    cursor = 0
    for (ps, pe) in prot:
        if ps > cursor:
            _split_sentences(text, cursor, ps, pieces)
        pieces.append((ps, pe, True))
        cursor = pe
    if cursor < len(text):
        _split_sentences(text, cursor, len(text), pieces)
    return pieces


def _split_sentences(text: str, lo: int, hi: int, out: list[tuple[int, int, bool]]) -> None:
    cursor = lo
    for m in _SENT_END.finditer(text, lo, hi):
        if m.end() <= hi:
            out.append((cursor, m.end(), False))
            cursor = m.end()
    if cursor < hi:
        out.append((cursor, hi, False))


def deco_start(unit: dict[str, Any]) -> int:
    """单元的**装饰前缀起点**（`# ` 之前）。

    **不要写成 `unit.get("cut_pos") or unit["start"]`**：`cut_pos=0`（文首标题）
    是假值，`or` 会把它吞掉退回 `start`（=2，即 `# ` 之后），于是"文首标题"
    被当成普通单元、被当成节边界、被播种成切点 —— 一个假值把一个偏移量改错了。
    """
    cp = unit.get("cut_pos")
    return int(cp) if cp is not None else int(unit["start"])


def section_heading_units(doc: ParsedDocument, *,
                          level_max: int | None = None,
                          units: list[dict[str, Any]] | None = None,
                          ) -> tuple[list[dict[str, Any]], int, dict[int, int]]:
    """**"节"的唯一定义**：哪些标题单元算章节边界。

    返回 `(节标题单元, 生效的 level_max, 各 level 计数)`。

    默认口径：**最浅那一层里"能定义节"的那一层**——从最浅层开始往下走，取第一个
    标题数 ≥2 的层。

    理由不是"1 级更高级"，而是业务 Word 文档里再往下的层级（`1、` / `（1）`）在不同文档里
    语义完全不同 —— `textlayer` 只把 `一、` 这层识别成标题，正是因为 `1、` 既可能是标题
    也可能是列表项，强行识别会造出十几个假边界。所以"节"只在这几层里选。

    为什么不能直接用最浅层：**只有文档标题一层时，最浅层等于"没有节"**。实测
    《客户协商减免处理流程（一线版）》是 `# 标题` + 6 个 `## 一、…六、`，min level=1
    只有一个标题，于是 c1@700 把 `## 三、减免策略` 和 `## 四、注意事项` 装进同一块，
    而 G3 因为"节只有 1 个"判不出跨节 —— 门禁全绿、切分却在混节。一个标题定义不了
    节边界；往下取第一个真有多节的层，才是这份文档作者眼里的"章节"。

    为什么必须一处定义：c2 的章节播种（union）与 G3 的跨节判定必须用同一个集合，
    否则"播种了 level-1 却按全部 heading 计跨节"，跨节永远消不掉。
    """
    unis = units if units is not None else structural_units(doc)
    levels: dict[int, int] = {}
    heads: list[dict[str, Any]] = []
    for u in unis:
        if u["kind"] != "heading":
            continue
        lvl = int(u.get("level") or 1)
        levels[lvl] = levels.get(lvl, 0) + 1
        heads.append(u)
    if not heads:
        return [], 0, levels
    exact = False
    if level_max is None:
        top = min(levels)
        if levels[top] < 2:
            deeper = sorted(lvl for lvl, n in levels.items() if lvl > top and n >= 2)
            if deeper:
                top = deeper[0]
                # 降级之后**只取恰好这一层**：更浅的那层是文档标题
                # （`# 客户协商减免处理流程（一线版）`），把它也算成节，第一个块就会
                # 同时属于"标题节"和"一、适用团队"，G3 判跨节 —— 明明没跨。
                exact = True
    else:
        top = max(1, int(level_max))
    if exact:
        picked = [u for u in heads if int(u.get("level") or 1) == top]
    else:
        picked = [u for u in heads if int(u.get("level") or 1) <= top]
    # 列表**保留**文首标题（可追溯：它就是节列表的第一项）；但 `deco_start==0` 这条
    # 边界永远跨不过（位置 0 之前没有块），所以下面 partition_integrity 计"跨节"时
    # 把它排除 —— 否则每个候选的首块都会被误判（实测 c1 全部中招）。
    picked = picked
    return picked, top, levels


def generated_protect(doc: ParsedDocument) -> list[tuple[int, int]]:
    """图片转录块等**生成内容**的保护区 —— 与表格同等待遇：不许从中间下刀。

    为什么需要：图内容的转录是"标题/节点/判断条件/走向"的结构化列表，从中间切开
    会得到从半截边列表开始的块（实测 c3 就在转录中间下了一刀）。宁可超 T_max 整块保留。
    """
    spans = (doc.parse_meta.get("generated_spans") or []) if hasattr(doc, "parse_meta") else []
    return sorted((int(s["start"]), int(s["end"])) for s in spans)


def _is_pure_heading_lead_in(preamble: str) -> bool:
    """文首这一段是不是"只有标题、没有正文"（典型：文档大标题）。

    这种前导不是一节，收口只会得到一个 19 字的纯标题块。它跟第一节合成一块才对；
    而带正文的短节（`一、适用团队` + 47 字）**必须**照旧收口 —— 否则就是真的跨节了
    （G3 会抓，而且抓得对）。
    """
    lines = [ln.strip() for ln in preamble.splitlines() if ln.strip()]
    return bool(lines) and all(ln.startswith("#") for ln in lines)


def _is_label_text(fragment: str) -> bool:
    """这段文字是不是"只是名字"（标题，或若干行小标题）。

    按**行**判，不是整体判：一份文档常在表格前堆几个编号小标题
    （`3、与借款人协商减免前…` / `（1）…` / `（2）…` / `4、常规减免策略`），
    整体长度超过 60 就判"不是名字"，它们就会被切成一个孤立的标签块，
    而表格块依旧从表头开始 —— 名字和内容还是分家。
    """
    lines = [ln.strip() for ln in fragment.strip().splitlines() if ln.strip()]
    if not lines or len(lines) > 8:
        return False
    for line in lines:
        if line.startswith("#"):
            continue
        if len(line) > _CAPTION_MAX_CHARS or not _CAPTION_UNIT.match(line):
            return False
        if line.endswith("。"):
            return False
    return True


def _split_oversize(text: str, base_start: int,
                    limit_tokens: int, *, min_chars: int = 24,
                    protect: "list[tuple[int, int]] | tuple[tuple[int, int], ...]" = (),
                    ) -> list[tuple[int, int, str]]:
    """把超长块拆成若干 span，返回 (start, end, kind)。

    三条纪律，都是被真实文档逼出来的：

    **表格不可分**（kind="table_atomic"）：任何切点都不许落进 markdown 表格行内部。
    实测两种破法：① 每个表格行各自成块，产出 `| 工单渠道标签满足其一…` 这种半行坏
    Markdown / 没有表头的纯数据行；② "标题+表"混排块被句末切刀切进表格第 5 行。
    表格整块保留，宁可超过 T_max 并如实记 `atomic_tokens`（不能"复制表头到每个分段"：
    那会让 chunk.text != content_md[start:end]，破坏全代码库依赖的偏移真值不变量）。

    **不留碎片**：句末累加之后若尾块短于 `min_chars`，并入前一块 —— 实测出过 2 字符
    的块（正好是 `"# "` 标题前缀），这种块送去做抽取纯属浪费。

    **不制造孤儿标题**：块尾若只剩一个标题行（正文被切到下一块），把标题挪到下一块。
    """
    # 外部保护区（生成内容块）：绝对坐标 → 局部坐标后并入表格保护区。
    local_protect = sorted({(max(0, a - base_start), min(len(text), b - base_start))
                            for a, b in protect if b > base_start and a < base_start + len(text)})
    pieces = _pieces(text, extra_protect=local_protect)
    if not pieces:
        return []
    out: list[tuple[int, int, str]] = []
    cur_lo: int | None = None
    cur_hi = 0
    cur_table = False

    def flush() -> None:
        nonlocal cur_lo, cur_hi, cur_table
        if cur_lo is None:
            return
        kind = "table_atomic" if cur_table else "sentence"
        out.append((base_start + cur_lo, base_start + cur_hi, kind))
        cur_lo = None
        cur_hi = 0
        cur_table = False

    i = 0
    n = len(pieces)
    while i < n:
        ps, pe, is_tbl = pieces[i]
        if cur_lo is None:
            cur_lo, cur_hi, cur_table = ps, pe, is_tbl
            i += 1
            continue
        cand_end = pe
        # **小标题/标题 + 表格 = 一块**：表格本来就按原子单元保护（允许超 T_max），
        # 把它的名字也一起带上是零成本的；反过来（名字单独一块）实测就产出了
        # `[100,122) 2、执行/判断标准（20250528更）` 这种 22 字的孤儿标签块，
        # 而表格块开头仍然是表头 —— 名字和内容还是分家。
        if is_tbl and _is_label_text(text[cur_lo:ps]):
            out.append((base_start + cur_lo, base_start + pe, "table_atomic"))
            cur_lo = None
            cur_hi = 0
            cur_table = False
            i += 1
            continue
        if estimate_tokens(text[cur_lo:cand_end]) <= limit_tokens:
            cur_hi, cur_table = cand_end, cur_table or is_tbl
            i += 1
            continue
        # 放不下了：先收口，再从这一片子重新开块
        flush()
        cur_lo = ps
        cur_hi = pe
        cur_table = is_tbl
        i += 1
        # 单片本身就超限（多半是整张表）：单独成块，超限也保留
        if is_tbl and estimate_tokens(text[ps:pe]) > limit_tokens:
            flush()
    flush()

    # **后处理一律用局部坐标**：`out` 里的 start/end 是绝对偏移，拿它去切 `text`
    # （局部字符串）会全部切空，于是"看起来都是空白碎片"→ 整个块被吞掉（实测：
    # 「四、参考话术」整块从分区里消失，K 少 1 而没人发现）。
    local = [(a - base_start, b - base_start, k) for (a, b, k) in out]

    # **尾行不许是标题**：`_split_sentences` 按 `\n` 切句，标题行（"# 三、注意事项\n"）
    # 是独立一片；贪心装填把表格装满后顺手就把这片标题装进左块，于是左块以标题结尾、
    # 标题的正文落到右块 —— 这就是"孤儿标题"（实测 c2@700 的 chunk4 结尾正是
    # "# 三、注意事项"）。标题必须跟着它的正文走，所以把尾部的标题行推给下一块。
    def _push_trailing_heading(spans: list[tuple[int, int, str]]) -> None:
        changed = True
        while changed:
            changed = False
            for i in range(len(spans) - 1):
                a, b, k = spans[i]
                seg = text[a:b]
                if not seg.strip():
                    continue
                stripped = seg.rstrip()
                last_nl = stripped.rfind("\n")
                head_from = a + (last_nl + 1)
                if not _HEAD_LINE.match(stripped[last_nl + 1:]):
                    continue
                nxt = spans[i + 1]
                spans[i] = (a, head_from, k)
                spans[i + 1] = (head_from, nxt[1], nxt[2])
                changed = True
                break

    _push_trailing_heading(local)

    # 尾块过短 → 并入前一块（相邻块，保证仍然连续覆盖）
    merged: list[tuple[int, int, str]] = []
    for span in local:
        if merged and (span[1] - span[0]) < min_chars:
            p0, p1, pk = merged[-1]
            merged[-1] = (p0, span[1], "table_atomic" if pk == "table_atomic" else pk)
            continue
        merged.append(span)
    # 只剩标题的碎片 → 并入下一块（前面已保证"标题+表"被吸进同一个保护区，
    # 所以这里处理的是纯标题块）。
    # 纯标题块：向前并进下一块（不能留成孤儿）
    out2: list[tuple[int, int, str]] = []
    for idx, span in enumerate(merged):
        s0, s1, k = span
        body = [ln for ln in text[s0:s1].splitlines() if ln.strip()]
        if len(body) <= 1 and _HEAD_LINE.match(body[0]) if body else False:
            if idx + 1 < len(merged):
                nxt = merged[idx + 1]
                merged[idx + 1] = (s0, nxt[1], nxt[2])
                continue
            if out2:
                p0, _p1, pk = out2[-1]
                out2[-1] = (p0, s1, pk)
                continue
        out2.append(span)
    # 纯空白碎片（一个换行符都不能单独成块：实测 c2 出过 1 token 的块）并入相邻块
    out3: list[tuple[int, int, str]] = []
    lead: int | None = None
    for span in out2:
        if text[span[0]:span[1]].strip() == "":
            if out3:
                prev = out3[-1]
                out3[-1] = (prev[0], span[1], prev[2])
            else:
                lead = span[0]
            continue
        if lead is not None:
            out3.append((lead, span[1], span[2]))
            lead = None
        else:
            out3.append(span)
    if lead is not None and out3:
        out3[-1] = (out3[-1][0], len(text), out3[-1][2])
    spans = [(base_start + a, base_start + b, k) for (a, b, k) in out3]
    # 硬不变量：拆分结果必须连续覆盖原文（不许留缝）。缝隙会让下游"少一块知识"
    # 却毫无征兆，必须在源头断掉。
    if spans:
        assert spans[0][0] == base_start, "split must start at the chunk start"
        assert spans[-1][1] == base_start + len(text), "split must end at the chunk end"
        for (a1, b1, _), (a2, b2, _) in zip(spans, spans[1:]):
            assert b1 == a2, f"split leaves a gap between {b1} and {a2}"
    return spans



# --------------------------------------------------------------------------- #
# 编号"伪标题"：`1、流程图` / `2、执行/判断标准` 这类短标签
# --------------------------------------------------------------------------- #
#: 编号标签最长多少字才算"只是名字"。实测语料里真标签是 5~20 字，
#: 真列表项是 29~175 字，24 是两类之间的空档。
PSEUDO_LABEL_MAX_CHARS = 24
#: 在伪标题处收口前，当前块至少要攒这么多 token —— 否则会得到一个
#: 「节标题 + 一行标签」的纯标题块（一线版行 9 的 `1、流程图` 就是这种）。
PSEUDO_MIN_FLUSH_TOKENS = 60

_NUM_LABEL = re.compile(r"^\s*[（(]?(\d{1,2})[）)]?\s*[、.．]")


def numbered_pseudo_headings(doc: ParsedDocument, *,
                             units: list[dict[str, Any]] | None = None,
                             label_max_chars: int = PSEUDO_LABEL_MAX_CHARS,
                             ) -> dict[int, dict[str, Any]]:
    """找出"整层都是并列短标签"的编号单元，返回 `{unit_pos: 证据}`。

    判据（四条同时成立，宁可漏不可错）：

    1. 作用域是**最内层标题**（即 `section_heading_units` 定义的"节"）；
    2. 该节内以编号开头的**单元**（段落单元，不是行内文本）至少 2 个；
    3. 这些编号单元**全部**很短（≤ `label_max_chars`）—— 只要有一条长，
       就说明这一节是真正的编号列表（如"三、注意事项"里 169 / 29 / 145 / 11 四条），
       不能按标题切；
    4. 每个编号单元后面紧跟的是**非编号**单元（一般是表格或大段正文），
       也就是"标签 + 内容"的配对，而不是并列项彼此相邻。

    只对"标签 + 内容"这种形态下刀：`1、流程图` 这种人读起来就是一个子的标题，
    内容（VLM 转录 / 判断标准表）跟在它后面。
    """
    unis = units if units is not None else structural_units(doc)
    section_units, _lvl, _cnt = section_heading_units(doc, units=unis)
    sec_starts = sorted(deco_start(su) for su in section_units)

    # 每个单元归属的节（用 start 对齐；pos 是 units 的下标，绝不能拿它去索引 heads）
    scope: list[int] = []
    j = -1
    hi = 0
    for u in unis:
        while hi < len(sec_starts) and sec_starts[hi] <= deco_start(u):
            j += 1
            hi += 1
        scope.append(j)

    numbered: dict[int, list[int]] = {}
    for pos, u in enumerate(unis):
        if u["kind"] != "paragraph":
            continue
        if not _NUM_LABEL.match(u["text"]):
            continue
        numbered.setdefault(scope[pos], []).append(pos)

    out: dict[int, dict[str, Any]] = {}
    for sc, poss in numbered.items():
        if sc < 0 or len(poss) < 2:
            continue
        if any(len(unis[p]["text"].strip()) > label_max_chars for p in poss):
            continue
        ok = True
        for p in poss:
            nxt = unis[p + 1] if p + 1 < len(unis) else None
            if nxt is None or (nxt["kind"] == "paragraph"
                               and _NUM_LABEL.match(nxt["text"])):
                ok = False
                break
        if not ok:
            continue
        for p in poss:
            out[p] = {"label": unis[p]["text"].strip()[:40],
                      "chars": len(unis[p]["text"].strip()),
                      "next_kind": unis[p + 1]["kind"] if p + 1 < len(unis) else "",
                      "scope": (unis[scope.index(sc)]["text"].strip()[:24]
                                if sc >= 0 and scope.count(sc) else "")}
    return out


def chunk_structural(doc: ParsedDocument, *, token_limit: int = 2000,
                     section_first: bool = True,
                     pseudo_headings: bool = True) -> Partition:
    """Greedy accumulate units up to `token_limit`, never splitting a unit unless
    forced. Boundaries always land on unit edges, hence `representation="id"`.

    `pseudo_headings`（默认开）：`1、流程图` / `2、执行/判断标准` 这类**编号伪标题**
    也当可切边界。判据见 `numbered_pseudo_headings()`：只有当整个节里所有编号单元
    都是短标签、且各自后面跟着正文（表格/长段落）时才成立 —— 真正的编号列表
    （`三、注意事项` 里 169/29/145/11 四条）不会被切开。

    `section_first`（默认开）：**章节边界优先于预算** —— 一个块里不许混两节。
    纯按预算装填的后果实测很清楚：`一、适用团队` 正文只有 47 字，远不到 T_max，
    贪心就一直装进 `二、客户要求提前结清处理流程`，直到那张 796 token 的图片块
    装不下才收口 —— 于是每个"章节远小于 T_max"的文档都必然出跨节块，c1 在 G3 上
    永远不合格。代价是极短的章节会自成一块（这是真事，交 G6/floor 去判）。
    """
    units = structural_units(doc)
    section_units, _sec_level, _sec_levels = section_heading_units(doc, units=units)
    section_positions = {pos for pos, u in enumerate(units)
                         if u["kind"] == "heading"
                         and any(u is su for su in section_units)
                         and deco_start(u) > 0}
    pseudo = (numbered_pseudo_headings(doc, units=units) if pseudo_headings else {})
    pseudo_positions = {pos for pos in pseudo if pos > 0}
    chunks: list[Chunk] = []

    cur_from = 0
    cur_start = (units[0]["cut_pos"] or units[0]["start"]) if units else 0
    cur_texts: list[str] = []
    cur_tokens = 0
    oversize_splits = 0
    pseudo_flushes = 0

    def flush(upto: int, end: int, boundary_kind: str = "structural") -> None:
        nonlocal cur_from, cur_start, cur_texts, cur_tokens
        if not cur_texts:
            return
        # 空块（start >= end）不能写出：标题守卫会把边界提到标题处，若当前组里
        # 只有那一个标题，就会 flush 出一个零长度块（实测 c1@200 的 [2340,2340)）。
        # 此时**不收口**，让标题跟着后面的超长单元一起进下一块。
        if cur_start >= end:
            cur_start = min(cur_start, end)
            return
        text = doc.content_md[cur_start:end]
        chunks.append(Chunk(
            chunk_id=len(chunks) + 1,
            start=cur_start, end=end, text=text,
            unit_from=cur_from, unit_to=upto,
            boundary_kind=boundary_kind,
        ))
        cur_texts = []
        cur_tokens = 0
        cur_from = upto + 1
        cur_start = end

    def _end_before(unit: dict[str, Any]) -> int:
        """上一块该收在哪 = 下一块的**起点**（严格连续，不留缝）。

        旧实现返回 `start - 1` 想"顺手抹掉一个换行"，结果每个块边界都留了 1 字符
        的缝：`md[160:161]` 不属于任何块。这种缝不会有任何报错，只会让"分区覆盖全文"
        这个前提悄悄失效（固化时的 `_check_coverage` 就是被它触发的）。
        """
        return deco_start(unit)

    def _span_end(pos: int) -> int:
        """unit `pos` 这一格的**装饰边界终点** = 下一个单元的起点（末单元到文末）。

        分区必须由这一串边界切成，才可能"连续覆盖全文"：内容终点 `unit["end"]`
        跟下一个起点之间还隔着 `\n\n`（标题还有 `# `），按它收口必然留缝。
        """
        if pos + 1 < len(units):
            return deco_start(units[pos + 1])
        return doc.char_count

    section_flushes = 0
    budget_flushes = 0
    caption_guard: list[dict[str, Any]] = []

    def _retreat_over_labels(boundary: int) -> int:
        """把边界往前退过"属于下一块内容的名字"：标题、以及段落形态的小标题。

        只退标题不够（实测）：`2、执行/判断标准（20250528更）` 是**段落**，它的表格
        超长被迫提前收口时，小标题就留在了上一块，下一块开头直接是表头 —— 下游只能
        抽出一句没有主语的"执行标准"。小标题跟着它的内容一起走。
        """
        while boundary > 0:
            prev = units[boundary - 1]
            nxt = units[boundary] if boundary < len(units) else None
            if prev["kind"] == "heading":
                caption_guard.append({"cut": boundary, "moved_to": boundary - 1,
                                      "kind": "heading"})
                boundary -= 1
                continue
            if _is_caption_unit(prev, nxt):
                caption_guard.append({"cut": boundary, "moved_to": boundary - 1,
                                      "kind": "caption",
                                      "caption": str(prev.get("text"))[:40]})
                boundary -= 1
                continue
            break
        return boundary

    for pos, unit in enumerate(units):
        utok = estimate_tokens(unit["text"])

        # **章节边界优先**：到这里就收口，不管预算还剩多少。
        # 例外：当前攒下的还不到 `_MIN_SECTION_FLUSH_TOKENS`（典型是文首的文档标题），
        # 收口只会得到一个纯标题块 —— 它跟下面的第一节合成一块，信息量才不为零。
        # 编号伪标题：整节都是并列短标签时，标签本身就是子标题，在这里收口。
        # 门槛是"已经攒够 PSEUDO_MIN_FLUSH_TOKENS" —— 节首那个标签不能单独成块。
        if (pseudo_positions and pos in pseudo_positions and cur_texts
                and cur_tokens >= PSEUDO_MIN_FLUSH_TOKENS):
            flush(pos - 1, _end_before(units[pos]))
            pseudo_flushes += 1

        if (section_first and section_positions and pos in section_positions
                and cur_texts
                and not _is_pure_heading_lead_in(doc.content_md[0:_end_before(units[pos])])):
            flush(pos - 1, _end_before(units[pos]))
            section_flushes += 1

        if utok > token_limit:
            # oversize single unit: flush what we have, then split the unit itself。
            # 同样不能让标题留成孤儿：若本单元是标题的正文，关在标题之前。
            boundary = _retreat_over_labels(pos)
            if cur_texts:
                flush(boundary - 1, _end_before(units[boundary]))
            # 从**待发起点**起切，而不是从本单元的内容起点起切：标题守卫会把边界
            # 提前到标题处（标题属于下一块），若仍从表格起点起切，标题就被整段丢掉
            # （实测 c1@1200 的 `md[1356:1366]`「# 四、参考话术」凭空消失）。
            base = cur_start
            subs = _split_oversize(doc.content_md[base:_span_end(pos)], base, token_limit,
                                   protect=generated_protect(doc))
            atomic_tokens = 0
            for idx, (s, e, kind) in enumerate(subs):
                oversize_splits += 1
                if kind == "table_atomic":
                    atomic_tokens = estimate_tokens(doc.content_md[s:e])
                chunks.append(Chunk(
                    chunk_id=len(chunks) + 1, start=s, end=e,
                    text=doc.content_md[s:e],
                    unit_from=unit["index"], unit_to=unit["index"],
                    boundary_kind="oversize_split",
                    meta={"part": idx, "split_kind": kind,
                          **({"atomic_tokens": atomic_tokens} if atomic_tokens else {})},
                ))
            cur_from = unit["index"] + 1
            cur_start = _span_end(pos)
            continue

        if cur_tokens + utok > token_limit and cur_texts:
            budget_flushes += 1
            # close before this unit; boundary must not cut into the gap text.
            # 若这个单元是某个标题的正文，关在标题处 —— 否则标题成了块尾孤儿。
            boundary = _retreat_over_labels(pos)
            flush(boundary - 1, _end_before(units[boundary]))

        cur_texts.append(unit["text"])
        cur_tokens += utok
        if not cur_texts[:-1]:
            cur_from = unit["index"]
            # 用 min 而不是直接覆盖：标题守卫已经把边界提前到标题处（标题属于本块），
            # 直接写成本单元起点会把标题整行漏掉（实测 c1@1200/@2000 丢了
            # `md[1356:1366]`「# 四、参考话术」）。
            cur_start = min(int(cur_start), deco_start(unit))

    if cur_texts and units:
        flush(units[-1]["index"], doc.char_count)

    # Normalise: first chunk must start at 0 so the partition covers the document
    if chunks and chunks[0].start != 0:
        chunks[0].start = 0
        chunks[0].text = doc.content_md[0:chunks[0].end]
    if chunks and chunks[-1].end != doc.char_count:
        chunks[-1].end = doc.char_count
        chunks[-1].text = doc.content_md[chunks[-1].start:]

    return Partition(
        candidate="c1_structural",
        representation="id",
        chunks=chunks,
        meta={
            "token_limit": token_limit,
            "unit_count": len(units),
            "oversize_splits": oversize_splits,
            "section_first": section_first,
            "section_flushes": section_flushes,
            "pseudo_headings": {"enabled": bool(pseudo_headings),
                                "flushes": pseudo_flushes,
                                "candidates": {str(k): v for k, v in sorted(pseudo.items())}},
            "budget_flushes": budget_flushes,
            "caption_guard": caption_guard,
            "section_boundaries": sorted(deco_start(units[pos])
                                         for pos in section_positions),
            "llm_calls": 0,
            "representation_reason": "units built from physical structure; boundaries "
                                     "derived by index arithmetic, zero match risk",
        },
    )



# 段落形态的小标题：`2、执行/判断标准（20250528更）` `1、流程图` `（3）注意事项：`
# 它们没套标题样式，却是后面那段内容的名字。切点落在它后面 = 内容和名字分家。
_CAPTION_UNIT = re.compile(r"^\s*(?:[0-9０-９]{1,2}\s*[、.．]|[（(][0-9０-９一二三四五六七八九十]{1,2}[）)])\s*\S")
_CAPTION_MAX_CHARS = 60


def _is_caption_unit(unit: dict[str, Any], next_unit: dict[str, Any] | None) -> bool:
    """这个单元是不是"下一段内容的小标题"（要不要和它一起搬走）。"""
    if unit.get("kind") != "paragraph":
        return False
    text = str(unit.get("text") or "").strip()
    if not text or len(text) > _CAPTION_MAX_CHARS:
        return False
    if not _CAPTION_UNIT.match(text):
        return False
    if text.endswith("。"):
        return False                    # 以句号结尾的是正文句子，不是小标题
    if next_unit is None:
        return False
    # 只有后面真的跟着"被命名的东西"（表格 / 段落 / 列表）才算
    return str(next_unit.get("kind") or "") in {"table", "paragraph", "list", "heading"}



# 编号并列项：`1、` `（1）` `②` `1)`。它们是**一组**，被切开就等于把一条条款的
# 并列项拆散 —— 下一块从"3、先还款后减免…"开头，读者不知道这是谁的第三条。
_ITEM_TOP = re.compile(r"^\s*[0-9０-９]{1,2}\s*[、.．]\s*\S")
_ITEM_ANY = re.compile(
    r"^\s*(?:[0-9０-９]{1,2}\s*[、.．]|[（(]\s*[0-9０-９]{1,2}\s*[）)]"
    r"|[0-9０-９]{1,2}\s*[）)]|[①②③④⑤⑥⑦⑧⑨⑩])\s*\S")


def _item_number(text: str) -> int | None:
    m = re.match(r"^\s*([0-9０-９]{1,2})\s*[、.．]", text)
    if not m:
        return None
    digits = m.group(1).translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    return int(digits)


def _numbered_runs(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """找出"编号并列项组"：连续、编号递增的顶层条目（可夹带 `（1）` 子项）。

    只认**顶层**编号（`1、`），因为 `（1）` 属于上一条的子项，不该开启新组。
    组之间被标题/表格/普通段落隔开即视为断开 —— 那本来就是另一条知识。
    """
    runs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    last_no = 0
    for idx, unit in enumerate(units):
        text = str(unit.get("text") or "").strip()
        if unit.get("kind") != "paragraph":
            # 标题/表格打断一组；子项不算打断（它们属于当前条目）
            if unit.get("kind") != "table":
                if cur is not None:
                    runs.append(cur)
                cur, last_no = None, 0
            continue
        no = _item_number(text)
        if no is None:
            if _ITEM_ANY.match(text) and cur is not None:
                cur["end_idx"] = idx          # 子项并入当前条目
                continue
            if cur is not None:
                runs.append(cur)
            cur, last_no = None, 0
            continue
        if cur is not None and no == last_no + 1:
            cur["end_idx"] = idx
            last_no = no
            continue
        if cur is not None:
            runs.append(cur)
        cur = {"start_idx": idx, "end_idx": idx, "first_no": no}
        last_no = no
    if cur is not None:
        runs.append(cur)
    for run in runs:
        # **尾随表格属于最后一条**：`2、使用提前结清AI助手的场景：` 后面那张表就是
        # 这一条的正文。不并进来，组边界会落在表头前，表格又被单独切出去（73 token）。
        while (run["end_idx"] + 1 < len(units)
               and units[run["end_idx"] + 1].get("kind") == "table"):
            run["end_idx"] += 1
        head = units[run["start_idx"]]
        following = (units[run["end_idx"] + 1]
                     if run["end_idx"] + 1 < len(units) else None)
        run["start_pos"] = int(head.get("cut_pos", head["start"]))
        run["end_pos"] = (int(following.get("cut_pos", following["start"]))
                          if following is not None else None)
        run["items"] = run["end_idx"] - run["start_idx"] + 1
        run["tokens"] = None              # 由调用方按需计算（需要原文）
    return [r for r in runs if r["items"] >= 2]

def _boundary_index(unit_table: list[dict[str, Any]]) -> dict[int, int]:
    """`切点位置 -> 该位置开始的那个单元的下标`。

    键用 **`cut_pos`（装饰前缀起点）**，不用内容起点：切分一律切在 deco 前，
    用内容起点做键会让守卫在"块首就是标题"时查不到单元、静默跳过（实测 c2 的
    小标题守卫就是这么失效的）。
    """
    return {int(u.get("cut_pos", u["start"])): i for i, u in enumerate(unit_table)}


def ordered_hint(accepted: list[int], candidate: int) -> bool:
    """移动后的切点是否与已接受的切点冲突（倒退/重合）。"""
    return bool(accepted) and candidate <= accepted[-1]


def partition_from_cuts(
    doc: ParsedDocument,
    cuts: list[int],
    *,
    candidate: str,
    token_limit: int = 2000,
    unit_table: list[dict[str, Any]] | None = None,
    snap_to_units: bool = True,
    min_chunk_chars: int = 24,
    keep_cuts: "set[int] | frozenset[int] | None" = None,
    oversize_split: bool = True,
    representation: str | None = None,
    meta: dict[str, Any] | None = None,
) -> Partition:
    """从切点构块 —— c2/c3 共用，避免每个候选各写一套构块逻辑。

    `cuts` 是 0..char_count 内部的偏移（外部边界由本函数补齐）。切点若能从
    unit 表吸附到单元边界，就吸附（representation="id"）；不能则保留原偏移
    （representation="anchor"）。这个选择会**写进结果**，不是隐式的。

    超长块仍然要拆（用 `_split_oversize`），并记为 oversize_split：
    宁可承认"这里被迫硬切"，也不要放任一个超长块进下游。
    """
    limit = doc.char_count
    wanted = sorted({int(c) for c in cuts if 0 < int(c) < limit})

    snapped: list[int] = []
    snap_info: list[dict[str, Any]] = []
    # 可吸附的目标 = 内容起点 ∪ 装饰前缀起点。选最近的那个，平手时取**装饰起点**：
    # 切在内容起点上会把 "# " 留在上一块尾巴上，下一块开头变成没有 `#` 的裸标题。
    unit_starts = ([u["start"] for u in unit_table] if unit_table else [])
    unit_cuts = ([u.get("cut_pos", u["start"]) for u in unit_table] if unit_table else [])
    targets = sorted(set(unit_starts) | set(unit_cuts))
    for raw in wanted:
        if snap_to_units and targets:
            best = min(targets, key=lambda f: (abs(f - raw), 0 if f in unit_cuts else 1, f))
            if abs(best - raw) <= max(16, int(limit * 0.02)):
                snapped.append(best)
                snap_info.append({"raw": raw, "used": best, "mode": "unit_edge"})
                continue
        snapped.append(raw)
        snap_info.append({"raw": raw, "used": raw, "mode": "as_is"})

    # **切点必须落在单元边界上**（`snap_to_units=False` 的候选也必须过这一关）。
    # 模型给的锚点是"逐字复制的一段开头"，锚点定位可能落在一行**内部**：实测 c2 在
    # 2361 下刀，而 `2、使用提前结清AI助手的场景（20261009更）：` 这一行是 [2335,2364)，
    # 于是下一块以一个孤零零的 `：` 开头、并且 G4 判它"切在单元内部"。
    # 这是**合法性**约束，不是"吸到最近边界"的偏好，所以与 `snap_to_units` 无关。
    if unit_table:
        bounds = sorted({int(u.get("cut_pos", u["start"])) for u in unit_table})
        repaired: list[int] = []
        for pos, info in zip(snapped, snap_info):
            if pos in bounds or not bounds:
                repaired.append(pos)
                continue
            import bisect as _bisect

            k = _bisect.bisect_left(bounds, pos)
            left = bounds[k - 1] if k > 0 else bounds[0]
            right = bounds[k] if k < len(bounds) else bounds[-1]
            used = right if abs(right - pos) <= abs(pos - left) else left
            info.update({"raw": info["raw"], "used": used, "mode": "inside_unit"})
            repaired.append(used)
        snapped = repaired

    # **提升到装饰前缀**：切点在单元内容起点上时，往前挪到 "# " 之前。
    # 不提升的后果（实测每一个标题处都会发生）：上一块尾巴剩一个孤零零的 "# "，
    # 下一块开头是 "一、适用团队" 这样的**裸标题**（已经失去 # 标记，下游读不出层级）。
    start_to_cut = {u["start"]: u.get("cut_pos", u["start"]) for u in (unit_table or [])}
    promoted: list[int] = []
    for pos in snapped:
        target = start_to_cut.get(pos)
        if target is not None and target != pos and 0 < target < limit:
            snap_info = [info for info in snap_info]
            promoted.append(target)
            continue
        promoted.append(pos)
    if unit_table:
        for info in snap_info:
            if info["used"] in start_to_cut:
                cut = start_to_cut[info["used"]]
                if cut != info["used"]:
                    info["used"] = cut
                    info["mode"] = "unit_deco"
    snapped = promoted

    # **标题不能和它的正文分家**：切点若正好落在"标题的后继块"起点上，块尾就成了
    # 一个没有正文的孤儿标题（实测 c2 在表格起点 161 下刀，把
    # "二、客户要求提前结清处理流程" 留在了上一块尾巴上）。这种切点往前挪到标题起点，
    # 标题与正文一起进下一块；挪不动（与前一切点太近）就丢掉这个切点。
    heading_guard: list[dict[str, Any]] = []
    if unit_table:
        start_index = _boundary_index(unit_table)
        guarded: list[int] = []
        for pos in snapped:
            idx = start_index.get(pos)
            if idx is not None and idx > 0 and unit_table[idx - 1]["kind"] == "heading":
                head_cut = int(unit_table[idx - 1].get("cut_pos")
                               or unit_table[idx - 1]["start"])
                heading_guard.append({"cut": pos, "moved_to": head_cut})
                pos = head_cut
            guarded.append(pos)
        snapped = guarded

    # **小标题不能和它的内容分家**（用户直接指出的现象）：
    # 切点停在 `2、执行/判断标准（20250528更）` 之后，下一块开头就是
    # `| 流程节点 | 执行/判断标准 |` —— 表格与它的名字分属两块，下游只能抽出一句
    # 没有主语的"执行标准"。切点往前挪到小标题起点，名字和内容一起进下一块。
    caption_guard: list[dict[str, Any]] = []
    if unit_table:
        start_index = _boundary_index(unit_table)
        guarded = []
        for pos in snapped:
            idx = start_index.get(pos)
            if idx is not None and idx > 0:
                prev_unit = unit_table[idx - 1]
                nxt = unit_table[idx] if idx < len(unit_table) else None
                if _is_caption_unit(prev_unit, nxt):
                    cap_cut = int(prev_unit.get("cut_pos") or prev_unit["start"])
                    if not ordered_hint(guarded, cap_cut):
                        caption_guard.append({"cut": pos, "moved_to": cap_cut,
                                              "caption": str(prev_unit.get("text"))[:40]})
                        pos = cap_cut
            guarded.append(pos)
        snapped = guarded

    # **一组编号并列项不许拆散**（用户指出的现象）：`四、注意事项` 是 8 条并列项，
    # 模型在"第 2 条之后"下刀，下一块就从"3、先还款后减免的方案…"开头 —— 读者不知道
    # 这是谁的第三条，G3 也判不出（它只看章节）。判据：切点两侧都在**同一个编号递增
    # 序列**里，且这组自己放得进 T_max，就把切点挪到组边界（哪边近去哪边）。
    list_guard: list[dict[str, Any]] = []
    if unit_table:
        idx_by_pos = _boundary_index(unit_table)
        runs = []
        for run in _numbered_runs(unit_table):
            end_pos = run["end_pos"]
            if end_pos is None:
                end_pos = doc.char_count
            seg = doc.content_md[run["start_pos"]:end_pos]
            if estimate_tokens(seg) <= token_limit:
                runs.append(run | {"end_pos": end_pos})
        guarded = []
        for pos in snapped:
            idx = idx_by_pos.get(pos)
            if idx is not None:
                for run in runs:
                    # 判据是**位置**而不是"夹在两条之间"：组内的任何切点都算拆散
                    # （包括切在最后一条后面的那张表前面 —— 那张表是这一条的正文）。
                    if run["start_pos"] < pos < run["end_pos"]:
                        left, right = run["start_pos"], run["end_pos"]
                        used = right if abs(right - pos) < abs(pos - left) else left
                        if 0 < used < limit and not ordered_hint(guarded, used):
                            list_guard.append({"cut": pos, "moved_to": used,
                                               "items": run["items"],
                                               "first_no": run["first_no"],
                                               "why": "numbered_list_split"})
                            pos = used
                        break
            guarded.append(pos)
        snapped = guarded

    ordered: list[int] = []
    dropped_nonmono: list[int] = []
    for pos in sorted(snapped):
        if ordered and pos <= ordered[-1]:
            dropped_nonmono.append(pos)     # 与上一切点重合/倒退：丢弃，不偷偷合并
            continue
        ordered.append(pos)
    dropped_edges = [p for p in ordered if p in (0, limit)]
    ordered = [p for p in ordered if p not in (0, limit)]

    # **不许切出"纯标题块"**（G2 抓的就是这个）：切点在标题后面一点点，就会得到一个
    # 只有 `# 客户协商减免处理流程（一线版）` 的块 —— 抽取站拿它什么都抽不出来。
    # 这类切点直接丢掉（等于把标题并进下一块）。实测来源：c2 的章节播种在文档标题
    # 之后 19 字符下刀。
    def _pure_heading(span_a: int, span_b: int) -> bool:
        lines = [ln.strip() for ln in doc.content_md[span_a:span_b].splitlines()
                 if ln.strip()]
        return bool(lines) and all(ln.startswith("#") for ln in lines)

    unstuck: list[dict[str, Any]] = []
    changed = True
    protect = set(keep_cuts or ())
    while changed and len(ordered) > 1:
        changed = False
        bounds = [0] + ordered + [limit]
        for i, cut in enumerate(ordered):
            if cut in protect:
                continue
            prev_edge, next_edge = bounds[i], bounds[i + 2]
            if _pure_heading(prev_edge, cut):
                unstuck.append({"cut": cut, "why": "chunk_before_is_heading_only"})
                ordered.pop(i)
                changed = True
                break
            if _pure_heading(cut, next_edge):
                unstuck.append({"cut": cut, "why": "chunk_after_is_heading_only"})
                ordered.pop(i)
                changed = True
                break

    # 太短的块必须挡掉：一个 3 字符的尾巴块既算不出 LI（没有 token），
    # 又把 SD 的余弦拉成噪声，而且它根本不是"一块知识"。
    bounds_all = [0] + ordered + [limit]
    kept: list[int] = []
    dropped_short: list[dict[str, Any]] = []
    short_kept: list[dict[str, Any]] = []
    for g in heading_guard:
        if g["moved_to"] not in ordered and g["cut"] == g["moved_to"]:
            g["note"] = "moved cut collided with an existing cut"
    protected_cuts = set(keep_cuts or ())
    dropped_blank: list[dict[str, Any]] = []
    for cut in ordered:
        prev_edge = kept[-1] if kept else 0
        # **空白块不许存在**：两个切点之间只剩 `\n\n` 时，它们描述的是同一个边界。
        # 实测（5 篇真实文档里 2 篇中招）：模型切在表格末尾 797，结构播种又切在标题
        # 起点 799，中间那 2 个字符被当成一块 —— 既抽不出知识，又让 K 虚高。
        # 合并方向：留下受保护的结构切点（章节边界不能丢），把另一个吞掉。
        if not doc.content_md[prev_edge:cut].strip():
            if kept and cut in protected_cuts and kept[-1] not in protected_cuts:
                dropped_blank.append({"cut": kept[-1], "merged_into": cut,
                                      "why": "blank_gap"})
                kept[-1] = cut
                continue
            dropped_blank.append({"cut": cut, "prev": prev_edge, "why": "blank_gap"})
            continue
        if cut - prev_edge < min_chunk_chars or limit - cut < min_chunk_chars:
            if cut in protected_cuts:
                # **结构播种的边界不许因为"块太短"被丢掉**：丢掉它等于把章节边界
                # 抹掉（跨节缺陷就是这么来的）。短就短，交给 G6 去判。
                kept.append(cut)
                short_kept.append({"cut": cut, "left_chars": cut - prev_edge,
                                   "right_chars": limit - cut})
                continue
            dropped_short.append({"cut": cut, "left_chars": cut - prev_edge,
                                  "right_chars": limit - cut})
            continue
        kept.append(cut)
    # 末尾同理：最后一切点之后只剩空白 → 那块也是空白块
    if kept and not doc.content_md[kept[-1]:].strip():
        dropped_blank.append({"cut": kept[-1], "tail": True, "why": "blank_gap"})
        kept.pop()
    ordered = kept

    # **最后一道：标签守卫幂等重跑。**
    # 前面的守卫作用在**中间态**切点上，而"空白块合并"（`kept[-1] = cut`）和
    # "太短丢点"会在之后**换一个位置留下** —— 等于给守卫塞了一个没检查过的新切点。
    # c3 实测正漏在这里：块边界落在 `1、流程图`(78)，守卫把它挪到章节标题(61)，
    # 合并阶段又退回 78，块尾留下一个没有正文的 `## 二、客户协商减免处理流程`（G2 孤儿
    # 标题 + G3 跨节 + G6 碎块 三条同时挂）。所以对**最终**切点再跑一遍：
    # 不变式不该依赖"哪条路径生成的切点"。
    label_guard: list[dict[str, Any]] = []
    if unit_table and ordered:
        idx_by_pos = _boundary_index(unit_table)
        fixed: list[int] = []
        for pos in ordered:
            idx = idx_by_pos.get(pos)
            if idx:
                prev_unit = unit_table[idx - 1]
                nxt = unit_table[idx] if idx < len(unit_table) else None
                if prev_unit["kind"] == "heading" or _is_caption_unit(prev_unit, nxt):
                    target = int(prev_unit.get("cut_pos") or prev_unit["start"])
                    if 0 < target < limit and not ordered_hint(fixed, target):
                        label_guard.append({"cut": pos, "moved_to": target,
                                            "why": "label_owner"})
                        pos = target
            fixed.append(pos)
        dedup: list[int] = []
        for pos in sorted(fixed):
            if not dedup or pos > dedup[-1]:
                dedup.append(pos)
        ordered = dedup

    bounds = [0] + ordered + [limit]
    chunks: list[Chunk] = []
    oversize = 0
    for idx in range(len(bounds) - 1):
        start, end = bounds[idx], bounds[idx + 1]
        if end <= start:
            continue
        if oversize_split and estimate_tokens(doc.content_md[start:end]) > token_limit:
            subs = _split_oversize(doc.content_md[start:end], start, token_limit,
                                   protect=generated_protect(doc))
            for sub_idx, (s, e, kind) in enumerate(subs):
                oversize += 1
                chunks.append(Chunk(
                    chunk_id=len(chunks) + 1, start=s, end=e,
                    text=doc.content_md[s:e], unit_from=-1, unit_to=-1,
                    boundary_kind="oversize_split",
                    meta={"part": sub_idx, "split_kind": kind}))
            continue
        unit_from = unit_to = -1
        if unit_table:
            inside = [u["index"] for u in unit_table if start <= u["start"] < end]
            if inside:
                unit_from, unit_to = inside[0], inside[-1]
        chunks.append(Chunk(
            chunk_id=len(chunks) + 1, start=start, end=end,
            text=doc.content_md[start:end], unit_from=unit_from, unit_to=unit_to,
            boundary_kind="structural"))

    # 表示层由调用方**声明**优先：c3 的边界落在句子起点上，既不是编号也不是锚点
    # 解析出来的位置，硬塞进 "anchor" 会让人误以为是模型锚点降级的产物。
    derived_rep = ("id" if (snap_to_units and unit_table and
                            all(i["mode"] == "unit_edge" for i in snap_info))
                   else "anchor")
    representation = representation or derived_rep
    payload_meta = {
        "token_limit": token_limit,
        "cuts_requested": wanted,
        "cuts_used": ordered,
        "cuts_snapped": snap_info,
        "cuts_dropped_nonmono": dropped_nonmono,
        "cuts_dropped_edges": dropped_edges,
        "cuts_dropped_too_short": dropped_short,
        # 收口层的两类修复都留痕：**"修好了"和"没发生"必须可区分**，
        # 否则报告里看到 `cuts_dropped_too_short: []` 会以为模型这次很乖。
        "cuts_repaired_inside_unit": [i for i in snap_info
                                      if i.get("mode") == "inside_unit"],
        "cuts_unstuck_heading_only": unstuck,
        "cuts_list_guard": list_guard,
        "cuts_label_guard": label_guard,
        "cuts_dropped_blank": dropped_blank,
        "cuts_kept_below_min": short_kept,
        "min_chunk_chars": min_chunk_chars,
        "oversize_split_enabled": oversize_split,
        "oversize_splits": oversize,
        "representation_reason": (
            "boundaries snapped onto physical unit edges -> index arithmetic"
            if representation == "id" else
            "boundaries kept as raw offsets (unit table missing or snap too far) "
            "-> anchor representation"),
    }
    payload_meta.update(meta or {})
    return Partition(candidate=candidate, representation=representation,
                     chunks=chunks, meta=payload_meta)


def split_oversize_partition(doc: ParsedDocument, part: Partition,
                             *, token_limit: int) -> tuple[Partition, int]:
    """把超长块拆开 —— **在 K 统计完成之后**单独做。

    顺序很重要：K 是"切了几刀"的度量，超长拆分是尺寸兜底，两者混在一个数里
    会让 `k_raw` 看起来像模型切了很多刀（实测就出过：1 个锚点边界报成 K=4）。
    """
    chunks: list[Chunk] = []
    splits = 0
    for chunk in part.chunks:
        if estimate_tokens(chunk.text) <= token_limit:
            chunks.append(chunk)
            continue
        protected = generated_protect(doc)
        for idx, (s, e, kind) in enumerate(_split_oversize(chunk.text, chunk.start,
                                                          token_limit, protect=protected)):
            splits += 1
            chunks.append(Chunk(
                chunk_id=0, start=s, end=e, text=doc.content_md[s:e],
                unit_from=chunk.unit_from, unit_to=chunk.unit_to,
                boundary_kind="oversize_split",
                meta={"part": idx, "split_kind": kind,
                      "parent_k": chunk.chunk_id,
                      **({"atomic_tokens": estimate_tokens(doc.content_md[s:e])}
                         if kind == "table_atomic" else {})}))
    for idx, chunk in enumerate(chunks, start=1):
        chunk.chunk_id = idx
    out = Partition(candidate=part.candidate, representation=part.representation,
                    chunks=chunks,
                    meta={**part.meta, "oversize_splits": splits,
                          "k_before_oversize": part.k})
    return out, splits


_HEAD_PREFIX_GAP = re.compile(r"^[ \t\r\n]*#{1,6}[ ]$")


def _legal_cut_positions(doc: ParsedDocument, units: list[dict[str, Any]]) -> set[int]:
    """所有**不破坏结构**的切点：单元内容起点/终点，以及它们前面只隔空白与前缀的位置。

    这一条是为了不误报：实测 c2 有 `cut@65`（切在 `# 一、适用团队` 之前）和
    `cut@2324`（切在 `\n# 五、修订记录` 之前），两者都是**完全正确**的切点，
    旧度量却把它们报成 off-edge —— 度量假警报会让人去修没坏的地方。
    """
    md = doc.content_md
    legal: set[int] = set()
    for u in units:
        for anchor in (u["start"], u["end"], u.get("cut_pos", u["start"])):
            legal.add(anchor)
            p = anchor
            while p > 0 and anchor - p < 8:
                p -= 1
                gap = md[p:anchor]
                if gap.strip() == "" or _HEAD_PREFIX_GAP.match(gap):
                    legal.add(p)
                else:
                    break
    return legal


def section_spans_of(doc: ParsedDocument,
                     section_units: list[dict[str, Any]] | None = None
                     ) -> list[tuple[int, int]]:
    """「节区间」列表：从某个节标题的装饰起点，到下一个节标题（末节到文末）。

    文首那一段（文档标题 + 第一节）算第一节的区间，所以标题不会被数成额外一节。
    抽成函数是因为有两处要同一口径：跨节判定（`partition_integrity`）与碎块豁免
    （`select` 的 G6）。
    """
    if section_units is None:
        section_units = section_heading_units(doc)[0]
    bounds = sorted({deco_start(u) for u in section_units})
    if not bounds:
        return []
    # **第一段从 0 开始**（而不是再补一个 `(0, bounds[0])` 的"标题段"）：补一段等于
    # 把文档标题当成独立一节，于是"文档标题 + 第一节"合成的那一块被判成跨节、判成碎块
    # （实测 c1@700 首块挂在 G3+G6 上，而它其实只覆盖第一节）。
    bounds[0] = 0
    return [(bounds[i], bounds[i + 1] if i + 1 < len(bounds) else doc.char_count)
            for i in range(len(bounds))]


def labelled_spans_of(doc: ParsedDocument, *,
                      units: list[dict[str, Any]] | None = None
                      ) -> list[tuple[int, int]]:
    """「结构原子区间」：把节区间再按**编号伪标题**切一层。

    每个 span 是"标签 + 它的正文"（如 `2、执行/判断标准` + 判断标准表）—— 这是切分器
    能产出的**最小合法结构块**：再往下切就切进标签或表格内部了。

    为什么要单独一个函数：G3 的跨节判定必须按**节**算（一个块里两支业务的正文才是混节），
    而 G6 的碎块豁免必须按**最小原子**算。两者口径不同，混用会一边误报一边漏报。
    """
    unis = units if units is not None else structural_units(doc)
    spans = section_spans_of(doc)
    pseudo = numbered_pseudo_headings(doc, units=unis)
    if not pseudo:
        return spans
    cuts = sorted({deco_start(unis[pos]) for pos in pseudo})
    out: list[tuple[int, int]] = []
    for s0, e0 in spans:
        inner = [s0] + [c for c in cuts if s0 < c < e0] + [e0]
        pieces = [(a, b) for a, b in zip(inner, inner[1:]) if b > a]
        # 节开头那一小段（节标题 + 第一个标签）不单独算原子：第一个标签永远切不动
        # （60 token 守卫），它和节标题本来就是一块 —— 与"文档标题并入第一节"同一口径。
        if len(pieces) > 1:
            pieces = [(pieces[0][0], pieces[1][1])] + pieces[2:]
        out.extend(pieces)
    return out


def partition_integrity(doc: ParsedDocument, partition: "Partition", *,
                        floor_tokens: int = 0) -> dict[str, Any]:
    """**结构完整性度量**：把「原子性 / 完整性 / 质量」变成可判定的数。

    为什么需要它：Pen（超长惩罚）在真实文档上恒为 0 —— `_split_oversize` 已经保证
    非原子块不超 T_max，实测一份带表的业务指引连 sentence/line/hard 强制切分都是 0 次。
    于是"块超长"这个量根本没有活干，而真正决定知识抽取好坏的三件事没人量：

      原子性（atomicity）  一个块里是否只有一个知识主题
                           -> `cross_section_chunks`：块内跨越 >=2 个标题的块数
                           -> `section_purity = 1 - cross/k`
      完整性（completeness）一个知识单元是否被切开
                           -> `cuts_off_unit_edge`：切点没落在结构单元边界上的数量
                              （c1 按构造恒为 0；c2/c3 的模型切点可能落在段落中间）
                           -> `orphan_heading_chunks`：标题成了块尾，正文进了下一块
                           -> `heading_only_chunks`：块里只有标题，没有正文
      质量（quality）      块本身是否可用
                           -> `tiny_chunks`：低于可用下限的块数
                           -> `table_atomic_oversize` / `split_kinds`：被迫降级的次数

    全部纯计算、0 次模型调用，可逐候选落盘并离线重放。

    标题来源不可用时（`heading_source="none"`）原子性指标**明确标不可用**，
    不返回 0：0 会被读成"没有跨节块"，那是完全相反的结论。
    """
    units = structural_units(doc)
    heading_units = [(u["start"], u["end"]) for u in units if u["kind"] == "heading"]
    # 合法切点 = 内容起点 ∪ 装饰前缀起点 ∪ 内容终点。
    # 只认内容起点会把 c2 的 `cut@65`（正好切在 "# 一、适用团队" 的 "# " 之前，
    # 这是**正确**位置）误报成 off-edge —— 度量假警报会让人去修没坏的地方。
    unit_edges = _legal_cut_positions(doc, units)
    chunks = list(partition.chunks)
    k = len(chunks)

    # ---- 完整性：切点是否落在结构单元边界上 ---- #
    cuts = [c.start for c in chunks[1:]]
    off_edge = [pos for pos in cuts if pos not in unit_edges]

    # ---- 完整性：标题孤儿 / 纯标题块 ---- #
    orphan, head_only = [], []
    for i, c in enumerate(chunks):
        inside = [u for u in units if c.start <= u["start"] < c.end]
        if not inside:
            continue
        if len(inside) == 1 and inside[0]["kind"] == "heading":
            head_only.append(i)
        if inside[-1]["kind"] == "heading" and i + 1 < k:
            # 标题是块内最后一个单元 -> 它的正文在下一块里
            orphan.append(i)

    # ---- 原子性：块内跨多少个小节 ---- #
    heading_source = str((doc.parse_meta or {}).get("heading_source") or "none")
    atomicity_available = heading_source != "none" and bool(heading_units)
    # 跨节的**唯一口径**（见 section_heading_units）：节 = 最浅那层标题。
    # 旧的 `cross_section_chunks` 按"任何 heading 单元"计，保留但不再作 G3 判据。
    section_units, section_level_max, levels_present = section_heading_units(
        doc, units=units)
    # **跨节的判据 = 块与几个"节区间"相交**（不是"几个边界落在块内"）。
    # 后者会漏掉最常见的一种：全书只切了一刀、这一块就包含整本书 —— 边界落在块内的
    # 只有第 2..N 节，第 1 节（从 0 开始）永远数不到，于是"整本糊成一块"反而不算跨节。
    # 节区间 = 从某个节标题的装饰起点，到下一个节标题（末节到文末）；文首那一段
    # （文档标题 + 第一节）算第一节的区间，所以标题不会被误数成额外一节。
    section_spans = section_spans_of(doc, section_units)
    cross_section, spanned = [], []
    for i, c in enumerate(chunks):
        n = sum(1 for s, _ in heading_units if c.start <= s < c.end)
        spanned.append(n)
        if n >= 2:
            cross_section.append(i)

    # ---- 质量 ---- #
    toks = [estimate_tokens(c.text) for c in chunks]
    # floor_tokens=0 表示**没有声明下限**：这时只报告实际最小值，不判 tiny。
    # 凭空定一个"块太小"的 token 数就是发明阈值，而这类阈值必须在语料上标定。
    tiny = [i for i, t in enumerate(toks) if floor_tokens and t < floor_tokens]
    kinds: dict[str, int] = {}
    for c in chunks:
        kind = (c.meta or {}).get("split_kind") or "unit"
        kinds[kind] = kinds.get(kind, 0) + 1
    atomic_over = [i for i, t in enumerate(toks)
                   if (chunks[i].meta or {}).get("split_kind") == "table_atomic"
                   and t > (partition.token_limit or t)]

    # 缺陷块集合：同时管**原子性**（跨节）与**完整性**（孤儿标题、纯标题、
    # 切在单元中间）。一个块只要命中最少一条就算缺陷块，缺陷率 = 缺陷块/K。
    # 不给三类缺陷编不同权重：没有证据说明哪个更严重，编权重就是发明阈值。
    cross_at_level: list[int] = []
    if atomicity_available and section_spans:
        for i, c in enumerate(chunks):
            n = sum(1 for s0, e0 in section_spans if s0 < c.end and e0 > c.start)
            if n >= 2:
                cross_at_level.append(i)

    # **缺陷口径 = G3 的口径**（按"节"而不是按"任何标题"）：一个块里同时有
    # `# 二、…` 和它的 `## 1、流程图` 是**正常结构**，不是缺陷。用全 heading 计数
    # 会让每个"章节+子标题"的正常块都被算缺陷，于是 defect_rate 与 G3 结论互相打脸
    # （实测 c1@400：G3 通过、defect_rate 却是 0.125）。全 heading 计数保留在
    # `cross_section_chunks` 里做诊断，不进缺陷率。
    defect = (set(cross_at_level) | set(orphan) | set(head_only)
              if atomicity_available else set())
    if atomicity_available:
        for pos in off_edge:
            for i, c in enumerate(chunks):
                if c.start <= pos < c.end:
                    defect.add(i)          # 切点落在单元内部 -> 该块开头是半截单元
                    break
    defect_rate = round(len(defect) / k, 6) if k and atomicity_available else None

    return {
        "heading_source": heading_source,
        "defect_chunks": sorted(defect) if atomicity_available else None,
        "defect_rate": defect_rate,
        "heading_count": len(heading_units),
        "k": k,
        # 原子性
        "atomicity_available": atomicity_available,
        "atomicity_reason": "" if atomicity_available else (
            "no headings in this document: cannot tell whether a chunk mixes topics"),
        "cross_section_chunks": cross_section if atomicity_available else None,
        "cross_section_chunks_by_section": (cross_at_level
                                            if atomicity_available else None),
        "section_level_max": section_level_max,
        "section_heading_count": len(section_units),
        "heading_levels_present": levels_present,
        "chunks_spanned_hist": spanned if atomicity_available else None,
        "section_purity": (round(1 - len(cross_at_level) / k, 6)
                           if atomicity_available and k else None),
        # 完整性
        "cut_count": len(cuts),
        "cuts_off_unit_edge": off_edge,
        "unit_integrity": (round(1 - len(off_edge) / len(cuts), 6)
                           if cuts else None),
        "orphan_heading_chunks": orphan,
        "heading_only_chunks": head_only,
        # 质量
        "floor_tokens": floor_tokens,
        "min_chunk_tokens": min(toks) if toks else None,
        "max_chunk_tokens": max(toks) if toks else None,
        "tiny_chunks": tiny,
        "split_kinds": kinds,
        "table_atomic_oversize": atomic_over,
    }


def validate_partition(part: Partition, doc: ParsedDocument) -> list[str]:
    """Structural checks that must hold for ANY candidate (AN-2 equivalent)."""
    problems: list[str] = []
    last_end = 0
    for c in part.chunks:
        if c.start < last_end:
            problems.append(f"chunk {c.chunk_id}: overlaps previous (start<last_end)")
        if c.end < c.start:
            problems.append(f"chunk {c.chunk_id}: negative span")
        if c.end > doc.char_count:
            problems.append(f"chunk {c.chunk_id}: end beyond document")
        last_end = c.end
    if part.chunks:
        if part.chunks[0].start != 0:
            problems.append("first chunk does not start at 0")
        if part.chunks[-1].end != doc.char_count:
            problems.append("last chunk does not cover to end of document")
    else:
        problems.append("empty partition")
    return problems