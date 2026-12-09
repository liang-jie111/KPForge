"""c3_topic：句子单元 + 滑窗分批 topic 聚类 + 嵌套子块。

采纳自旧系统 `knowledge_system/src/parser/semantic_tree_builder.py` 的
`_segment_sentences_to_blocks` / `_llm_segment_batch` / `_repair_blocks_range`，
但**不是原样搬**——设计文档 §4.1.1「采纳前必须修的 5 处」是准入条件，逐条落实：

| # | 旧实现 | 问题 | 这里怎么做 |
|---|---|---|---|
| 1 | 重试 `temperature += 0.2`（0.2→1.2） | 同文档重跑落在不同温度，§8 同口径对比失真 | 温度**固定 0.1**，重试**不加温**，只重试一次，仍失败判 `candidate_invalid` |
| 2 | JSON 解析失败 → 整批作为单块 | 静默产生 4000 token 的超长块、无告警 | 判 `candidate_invalid`，**不进 ChunkScore**，不留"看起来正常"的块 |
| 3 | `BLOCK_MAX(5000) > BLOCK_BATCH(4000)` | `_split_oversized_blocks` 永不触发 | 超长判定用 `T_max`（远小于窗口），`_split_oversize` 必然能触发 |
| 4 | `use_two_level` 全程从未分支 | 死参数 | **真正实现**：`children` 进 chunk meta，且超长块优先按子块边界拆 |
| 5 | `_merge_adjacent_paragraphs` 恒空转（`Paragraph.topic` 从不赋值） | 段落级 topic 合并没有运行过一次 | **不搬这个函数**。topic 标签直接落在 chunk 上（`chunk.meta["topic"]`），没有另一套"段落 topic"要同步 |

另外两处 KPForge 特有的改动，都是"不变量"要求的，不是偏好：

- **句子不能跨表格**。表格是原子单元（切开会丢表头、行结构失效，且下游指标全看不见），
  所以在建句子表时把表格当作**单个不可分项**参与聚类；切点只能落在项边界上。
- **标题不许成孤儿**。heading 与其后的第一句合成**一个项**，这样模型判边界时不可能
  把标题切到上一块末尾（孤儿标题是结构完整性指标里的一个缺陷）。

`c3` 的核心价值是**滑窗 + 推回**：`c2` 一次看全文但受上下文限制，`c3` 用窗口分批所以
任意长度都能处理，代价是丢失全局一致性。推回（pushback）就是那个代价的补丁 ——
一批切出多块、且最后一块恰好压到批尾而后面还有句子时，把它推回队首与下一批合并重切，
避免一个完整问答被窗口硬切成两块。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..core.types import ToolErrorCode, fail
from .structural import (
    Partition, estimate_tokens, partition_from_cuts, split_oversize_partition,
    structural_units,
)

# 与旧实现同名的常量，值也保持一致（docs 里点名引用过这两个数）
BLOCK_BATCH_TOKEN_LIMIT = 4000
MAX_CHILDREN = 12

_C3_TEMPERATURE = 0.1          # 固定，不加温（修 #1）
_C3_MAX_RETRY = 1              # 同温重试一次，仍失败就判无效
_ATOMIC_KINDS = {"table", "table_atomic", "code", "codeblock"}

# 句子边界：与旧实现同一族口径（中英标点都认），但要求**终止符**才算句子
_SENT_END = re.compile(r"[。！？；;!?]|\.(?=\s|$)")
# 长句兜底切分点（没有句末可用时才用，并如实记 coerced）
_CLAUSE_END = re.compile(r"[，,、：:]\s*")
_THINK_TAIL = re.compile(r"</think\s*>", re.I)


# --------------------------------------------------------------------- items --
@dataclass
class TopicItem:
    """聚类单元。`atomic=True` 的项（表格）内部不许切。"""
    index: int
    start: int
    end: int
    text: str
    tokens: int
    atomic: bool = False
    kind: str = "sentence"       # sentence | heading_merged | table | coerced
    unit_kind: str = "paragraph"
    # 可下刀的绝对位置（含 markdown 前缀）。`start` 是内容起点，按它下刀会把 "# "
    # 留在上一块尾巴上、下一块开头变成裸标题。默认与 start 相同，标题项往前挪。
    cut_start: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "start": self.start, "end": self.end,
                "tokens": self.tokens, "kind": self.kind,
                "atomic": self.atomic, "cut_start": self.cut_start}


def _split_unit_sentences(text: str, base: int, *,
                          max_item_tokens: int) -> list[tuple[int, int, str, str]]:
    """把一个单元切成 (start, end, text, kind)，偏移全部是**绝对偏移**。

    `kind` 只有两种：`sentence`（有句末标点）与 `coerced`（无句末、被迫按逗号/换行
    切出来的伪句子）。后者要计数，因为它就是"该文档不适合 c3"的证据。
    """
    out: list[tuple[int, int, str, str]] = []
    cursor = 0
    for m in _SENT_END.finditer(text):
        seg_end = m.end()
        seg = text[cursor:seg_end]
        if seg.strip():
            out.append((base + cursor, base + seg_end, seg, "sentence"))
        cursor = seg_end
    rest = text[cursor:]
    if rest.strip():
        out.append((base + cursor, base + len(text), rest, "sentence"))

    # 伪句子再兜底：单段仍超 max_item_tokens 时按逗号/冒号/换行切开
    final: list[tuple[int, int, str, str]] = []
    for start, end, seg, kind in out:
        if estimate_tokens(seg) <= max_item_tokens:
            final.append((start, end, seg, kind))
            continue
        pieces: list[tuple[int, int, str, str]] = []
        cur = 0
        for m in _CLAUSE_END.finditer(seg):
            pieces.append((start + cur, start + m.end(), seg[cur:m.end()], "coerced"))
            cur = m.end()
        if cur < len(seg):
            pieces.append((start + cur, end, seg[cur:], "coerced"))
        # 连逗号都没有的整段（例如 OCR 出来的无标点长串）：字符级兜底切成
        # 近似等长的片，否则单个 item 可以无穷长，批次与句流都失去意义。
        bounded: list[tuple[int, int, str, str]] = []
        for s0, e0, txt, kd in pieces:
            step = max(1, max_item_tokens * 2)      # 粗估：1 token ≈ 2 字符（中文）
            if estimate_tokens(txt) <= max_item_tokens or len(txt) <= step:
                bounded.append((s0, e0, txt, kd))
                continue
            pos = 0
            while pos < len(txt):
                cut = min(len(txt), pos + step)
                bounded.append((s0 + pos, s0 + cut, txt[pos:cut], "coerced"))
                pos = cut
        final.extend(bounded)
    return final


def build_items(doc: Any, *, max_item_tokens: int = 400) -> tuple[list[TopicItem], dict[str, Any]]:
    """建聚类单元表。

    三条规则（都不是可选优化）：
    1. 原子单元（表格）→ 单个 `atomic` 项，内部不许切；
    2. heading 与其后第一句合成一项（避免孤儿标题）；
    3. 无句末的长单元按逗号/换行切成伪句子，并计入 `coerced_chars`，
       这个比例是 `candidate_infeasible` 的判据（结构限制，不是长度限制）。
    """
    units = structural_units(doc)
    items: list[TopicItem] = []
    stats = {"units": len(units), "atomic_items": 0, "heading_merged": 0,
             "coerced_items": 0, "coerced_chars": 0, "total_chars": len(doc.content_md)}
    pending_heading: tuple[int, int, str] | None = None

    def _push(start: int, end: int, text: str, kind: str, *, atomic: bool,
              unit_kind: str, cut_start: int | None = None) -> None:
        items.append(TopicItem(index=len(items), start=start, end=end, text=text,
                               tokens=estimate_tokens(text), atomic=atomic,
                               kind=kind, unit_kind=unit_kind,
                               cut_start=cut_start if cut_start is not None else start))

    for u in units:
        kind = u["kind"]
        text = doc.content_md[u["start"]:u["end"]]
        # 图片转录块（`meta.is_generated`）与表格同级不可分：转录是"节点/判断条件/
        # 走向"的列表，从中间切一刀就是一个从半截边列表开始的 item（实测 c3 切过）。
        is_generated_block = bool((doc.blocks[u["index"]].meta or {}).get("is_generated"))
        if is_generated_block:
            if pending_heading is not None:
                h_start, h_end, h_text, h_cut = pending_heading
                _push(h_start, u["end"], h_text + "\n" + text, "heading_merged",
                      atomic=True, unit_kind=kind, cut_start=h_cut)
                pending_heading = None
            else:
                _push(u["start"], u["end"], text, "image_text", atomic=True,
                      unit_kind=kind, cut_start=u.get("cut_pos"))
            stats["atomic_items"] = stats.get("atomic_items", 0) + 1
            stats["image_text_items"] = stats.get("image_text_items", 0) + 1
            continue
        if kind in _ATOMIC_KINDS or _looks_like_table(text):
            if pending_heading is not None:      # 标题后直接跟表格：两者合一，标题不成孤儿
                h_start, h_end, h_text, h_cut = pending_heading
                _push(h_start, u["end"], h_text + "\n" + text, "heading_merged",
                      atomic=True, unit_kind=kind, cut_start=h_cut)
                pending_heading = None
            else:
                _push(u["start"], u["end"], text, "table", atomic=True,
                      unit_kind=kind, cut_start=u.get("cut_pos"))
            stats["atomic_items"] += 1
            continue
        if kind == "heading":
            if pending_heading is not None:
                # 连续两个标题：前一个单独成项（它确实没有正文可挂）
                h_start, h_end, h_text, h_cut = pending_heading
                _push(h_start, h_end, h_text, "sentence", atomic=False,
                      unit_kind="heading", cut_start=h_cut)
                pending_heading = None
            pending_heading = (u["start"], u["end"], text, u.get("cut_pos"))
            continue

        segs = _split_unit_sentences(text, u["start"], max_item_tokens=max_item_tokens)
        first = True
        for start, end, seg, seg_kind in segs:
            if first and pending_heading is not None:
                h_start, _h_end, h_text, h_cut = pending_heading
                _push(h_start, end, h_text + "\n" + seg, "heading_merged",
                      atomic=False, unit_kind=kind, cut_start=h_cut)
                pending_heading = None
                stats["heading_merged"] += 1
            else:
                _push(start, end, seg, seg_kind, atomic=False, unit_kind=kind,
                      cut_start=u.get("cut_pos") if first else None)
            if seg_kind == "coerced":
                stats["coerced_items"] += 1
                stats["coerced_chars"] += end - start
            first = False
    if pending_heading is not None:             # 文末孤立标题
        h_start, h_end, h_text, h_cut = pending_heading
        _push(h_start, h_end, h_text, "sentence", atomic=False,
              unit_kind="heading", cut_start=h_cut)
    return items, stats


def _looks_like_table(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    return len(lines) >= 2 and all(l.lstrip().startswith("|") for l in lines)


# ---------------------------------------------------------------------- prompt --
_SYSTEM = (
    "你是文档结构分析助手。任务是把一段连续文本切分为若干连续的知识块，"
    "每个知识块包含连续的句子区间并给出标题。"
)

_USER_TMPL = """## 任务
把下面的句子按语义划分成若干个**连续的知识块**，块之间不重叠、不遗漏，
合起来覆盖全部句子（id 0 到 {n_last}）。

## 分块原则
- 一个完整的问答、一条完整的规则及其条件/例外，是**一个知识块**，不要按细节拆散；
- 只在业务对象/流程/知识点真正切换时才切新块；
- 粒度**适中偏粗**：宁可一块略大，也不要碎成一句一块；
- 表格（`id: k` 项内以 `|` 开头的多行）是**不可分单元**，不得切在其内部。

## 边界锚定（最重要）
- 话题切换的那一句必须是新块的 `start`，不能留在上一块末尾；
- 若某块最后一句已经是新话题的引入（新的对象/手续/产品名/问句），
  说明边界切晚了：把该句移到下一块并作为其 `start`；
- 总述/引导句属于它所概括的主题块。

## 两级结构（可选）
仅当某块内部存在明显可独立成块的子主题时才用：父块 = 整体主题，
`children` = 各子主题（区间必须在父块内、互不重叠、最多两级）。否则不要为了两级而两级。

## 输出
严格 JSON，不要任何其它文字：

{{"blocks": [{{"topic": "块标题（2~8 字）", "start": 0, "end": 4}},
            {{"topic": "块标题", "start": 5, "end": 9,
              "children": [{{"topic": "子主题", "start": 6, "end": 7}}]}}]}}

## 待分块句子
{sentences}
"""


def build_prompt(items: Sequence[TopicItem]) -> str:
    numbered = "\n".join(f"id:{it.index}  text:{it.text.strip()}" for it in items)
    return (f"{_SYSTEM}\n\n"
            + _USER_TMPL.format(n_last=len(items) - 1, sentences=numbered))


# ---------------------------------------------------------------------- parse --
def _extract_json(text: str) -> Any:
    """取最后一个平衡的 JSON 对象。**拿不到就是解析失败**，不猜内容（修 #2）。"""
    if not text:
        return None
    body = _THINK_TAIL.split(text)[-1]
    start = body.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(body)):
        ch = body[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = body[start:i + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    # 只修一类最常见的毛病（尾随逗号），其余一律判失败
                    blob2 = re.sub(r",\s*([}\]])", r"\1", blob)
                    try:
                        return json.loads(blob2)
                    except json.JSONDecodeError:
                        return None
    return None


@dataclass
class TopicBlock:
    topic: str
    start: int
    end: int
    children: list["TopicBlock"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {"topic": self.topic, "start": self.start, "end": self.end}
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


def repair_blocks(raw: Any, lo: int, hi: int, *, force_coverage: bool,
                  max_children: int = MAX_CHILDREN) -> list[TopicBlock]:
    """规范化模型输出 → 连续、无重叠、可全覆盖的块（旧 `_repair_blocks_range`）。

    - 顶层 `force_coverage=True`：缺口并入前一块，保证 [lo, hi] 被完全覆盖；
    - 子块 `force_coverage=False`：缺口留给父块（父块自带那些句子）。
    """
    valid: list[TopicBlock] = []
    for b in (raw or []):
        if not isinstance(b, dict):
            continue
        topic = str(b.get("topic") or "").strip()
        if not topic:
            continue
        try:
            start = int(b.get("start"))
            end = int(b.get("end"))
        except (TypeError, ValueError):
            continue
        start = max(lo, min(start, hi))
        end = max(lo, min(end, hi))
        if end < start:
            continue
        blk = TopicBlock(topic=topic, start=start, end=end)
        kids = b.get("children")
        if isinstance(kids, list) and kids:
            blk.children = repair_blocks(kids, start, end,
                                         force_coverage=False,
                                         max_children=max_children)
        valid.append(blk)
    if not valid:
        return ([TopicBlock(topic="未分块", start=lo, end=hi)]
                if force_coverage else [])
    valid.sort(key=lambda x: x.start)
    merged: list[TopicBlock] = []
    for blk in valid:
        if merged and blk.start <= merged[-1].end:
            blk.start = merged[-1].end + 1
            if blk.start > blk.end:
                continue
        merged.append(blk)
    if not force_coverage:
        return merged[:max_children]
    if merged:
        if merged[0].start > lo:
            merged[0].start = lo
        for i in range(len(merged) - 1):
            if merged[i + 1].start > merged[i].end + 1:
                merged[i].end = merged[i + 1].start - 1
        if merged[-1].end < hi:
            merged[-1].end = hi
    return merged


# ------------------------------------------------------------------ clustering --
def _chat(llm: Any, prompt: str, config: Any) -> tuple[str, dict[str, int]]:
    try:
        result = llm.chat(prompt, max_tokens=min(config.llm_c2max_tokens, 1024),
                          temperature=_C3_TEMPERATURE)
    except Exception as exc:                            # noqa: BLE001
        raise fail(code=ToolErrorCode.MODEL_ERROR,
                   message=f"c3 model call failed: {exc}", retryable=True) from exc
    cost = getattr(result, "cost", None)
    return (getattr(result, "text", "") or ""), {
        "prompt_tokens": getattr(cost, "prompt_tokens", 0) if cost else 0,
        "completion_tokens": getattr(cost, "completion_tokens", 0) if cost else 0,
    }


def _segment_batch(llm: Any, batch: Sequence[TopicItem], config: Any,
                   telemetry: dict[str, Any]) -> list[TopicBlock] | None:
    """一批句子 → 块列表。解析失败重试一次（**同温**），仍失败返回 None（修 #1/#2）。"""
    prompt = build_prompt(batch)
    for k in ("llm_calls", "prompt_tokens", "completion_tokens"):
        telemetry.setdefault(k, 0)
    for attempt in range(_C3_MAX_RETRY + 1):
        raw, cost = _chat(llm, prompt, config)
        telemetry["llm_calls"] += 1
        telemetry["prompt_tokens"] += cost.get("prompt_tokens", 0)
        telemetry["completion_tokens"] += cost.get("completion_tokens", 0)
        js = _extract_json(raw)
        if isinstance(js, dict) and isinstance(js.get("blocks"), list) and js["blocks"]:
            telemetry["parse_retries"] = telemetry.get("parse_retries", 0) + attempt
            return repair_blocks(js["blocks"], 0, len(batch) - 1, force_coverage=True)
        telemetry["parse_failures"] = telemetry.get("parse_failures", 0) + 1
        telemetry["last_parse_error"] = (raw or "")[:200]
    return None


def cluster_windows(llm: Any, items: Sequence[TopicItem], config: Any, *,
                    batch_token_limit: int = BLOCK_BATCH_TOKEN_LIMIT,
                    telemetry: dict[str, Any] | None = None) -> list[TopicBlock] | None:
    """滑窗分批聚类 + **尾块推回**（c3 相对 c2 的核心价值）。

    推回规则（与旧实现同口径）：一批切出 >1 块、且最后一块跨 >1 个单元、且恰好压到批尾、
    后面还有句子 → 该块整体推回，与下一批合并重切。这样窗口边界不会把一个完整问答
    劈成两块。单句块与整批一块不推回（保证终止），另有安全阀兜底。

    游标只有一个 `next_start`：推回只是把下一批的起点往回挪，已经读过的后续单元
    仍在原处等着被重新纳入批次 —— 不需要额外的队列或回滚记账。
    """
    tel: dict[str, Any] = telemetry if telemetry is not None else {}
    blocks: list[TopicBlock] = []
    next_start = 0
    windows = 0
    pushbacks = 0
    max_pushbacks = len(items) + 10

    while next_start < len(items):
        batch: list[TopicItem] = []
        remaining = batch_token_limit
        i = next_start
        while i < len(items):
            it = items[i]
            if batch and it.tokens > remaining:
                break
            batch.append(it)
            remaining -= it.tokens
            i += 1
        if not batch:
            break
        windows += 1
        local = _segment_batch(llm, batch, config, tel)
        if local is None:
            return None

        if len(batch) == 1:
            blocks.append(TopicBlock(local[0].topic, next_start, next_start,
                                     local[0].children))
            next_start = i
            continue

        last = local[-1]
        has_more = i < len(items)
        if (has_more and len(local) > 1
                and (last.end - last.start) >= 1
                and last.end == len(batch) - 1
                and pushbacks < max_pushbacks):
            pushbacks += 1
            for blk in local[:-1]:
                blocks.append(TopicBlock(blk.topic, next_start + blk.start,
                                         next_start + blk.end, blk.children))
            # 下一批从被推回块的起点重新开始（它跨 ≥2 个单元，故游标必前进）
            next_start = next_start + last.start
            continue

        for blk in local:
            blocks.append(TopicBlock(blk.topic, next_start + blk.start,
                                     next_start + blk.end, blk.children))
        next_start = i

    tel["windows"] = windows
    tel["pushbacks"] = pushbacks
    tel["pushback_rate"] = round(pushbacks / max(windows, 1), 4)
    return blocks


def _assign_labels(chunks: Sequence[Any], blocks: Sequence[TopicBlock],
                   items: Sequence[TopicItem]) -> dict[int, dict[str, Any]]:
    """给每个 chunk 分配 topic 标签 —— **按区间包含**，不按"起点精确相等"。

    精确相等会漏三类块（实测都漏了）：

    1. **首块**：chunk 从 0 起，而第一个 item 从 2 起（行首 `#` 的偏移），永不相等；
    2. **超长拆分块**：它从块的中间起，本来就没有对应的块起点；
    3. **切点被丢掉的块**：`partition_from_cuts` 会因 `min_chunk_chars` 丢掉过短的
       切点（实测丢了一个 21 字的块），那个块的标签就没有归属。

    正确语义是"这块内容属于哪个 topic 块"，所以用区间：块首落在本 chunk 内的，
    取其中第一个；没有（说明本 chunk 是某块的延续/拆分）就继承**包含它起点的那个块**。
    继承来的标签要标 `inherited=True`，否则读报告的人会以为模型给了这个标签。
    """
    by_start: list[tuple[int, TopicBlock, int]] = [          # (abs start, block, idx)
        (items[b.start].start, b, i) for i, b in enumerate(blocks)
    ]
    out: dict[int, dict[str, Any]] = {}
    for ch in chunks:
        start, end = int(ch.start), int(ch.end)
        inside = [(abs_s, b, i) for abs_s, b, i in by_start if start <= abs_s < end]
        if inside:
            abs_s, blk, idx = inside[0]
            out[id(ch)] = {"topic": blk.topic, "block_index": idx,
                           "inherited": abs_s != start,
                           "sub_topics": [c.topic for c in blk.children]}
            continue
        host = None
        for abs_s, blk, i in by_start:
            if abs_s <= start:
                host = (abs_s, blk, i)
            else:
                break
        if host is None and by_start:
            host = by_start[0]
        if host is None:
            out[id(ch)] = {"topic": "", "block_index": -1, "inherited": True,
                           "sub_topics": []}
            continue
        out[id(ch)] = {"topic": host[1].topic, "block_index": host[2],
                       "inherited": True,
                       "sub_topics": [c.topic for c in host[1].children]}
    return out


# --------------------------------------------------------------------- guards --
def _cuts_from_blocks(items: Sequence[TopicItem],
                      blocks: Sequence[TopicBlock]) -> tuple[list[int], list[dict[str, Any]]]:
    """块边界 → 绝对切点。切点取"下一块第一个项的 start"，**永不落在项内部**。"""
    cuts: list[int] = []
    dropped: list[dict[str, Any]] = []
    for i in range(len(blocks) - 1):
        nxt = blocks[i + 1]
        if nxt.start >= len(items) or nxt.start <= 0:
            continue
        pos = items[nxt.start].cut_start or items[nxt.start].start
        if cuts and pos <= cuts[-1]:
            dropped.append({"at": pos, "reason": "non-monotonic"})
            continue
        cuts.append(pos)
    return cuts, dropped


# ------------------------------------------------------------------ orchestrator --
def c3_split(llm: Any, doc: Any, *, config: Any,
             batch_token_limit: int = BLOCK_BATCH_TOKEN_LIMIT,
             token_limit: int | None = None,
             k_cap: int | None = None) -> dict[str, Any]:
    """跑一次 c3。失败返回 `partition=None` + `reason`，**不返回看起来正常的空划分**。"""
    if llm is None or not hasattr(llm, "chat"):
        raise fail(code=ToolErrorCode.UNSUPPORTED,
                   message="c3 needs an LLM client with .chat()")
    limit = token_limit or config.chunk_token_limit
    window = max(1000, int(batch_token_limit))
    items, item_stats = build_items(doc, max_item_tokens=max(200, limit // 2))

    telemetry: dict[str, Any] = {
        "c3_window_tokens": window,
        "token_limit": limit,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "temperature": _C3_TEMPERATURE,
        "items": len(items),
        "item_stats": item_stats,
        "windows": 0, "pushbacks": 0, "pushback_rate": 0.0,
        "blocks_raw": 0, "blocks_final": 0,
        "nesting_hist": {}, "nesting_max": 0,
        "topic_distinct": 0, "topic_repeat_rate": 0.0,
        "topic_adjacent_duplicate_rate": 0.0,
        "k_raw": 0, "k_final": 0, "k_with_oversize_split": 0,
        "oversize_splits": 0, "oversize_split_by_children": 0,
        "cuts_dropped_too_short": [],
        "atomic_snapped": 0, "atomic_dropped": [],
        "candidate_invalid": False, "failure_reason": "",
    }

    # ---- 可行性：句子边界认不出来时 c3 不成立（结构限制，不是长度限制）----
    total = max(1, item_stats["total_chars"])
    coerced_ratio = item_stats["coerced_chars"] / total
    telemetry["coerced_char_ratio"] = round(coerced_ratio, 4)
    if coerced_ratio > 0.5:
        telemetry["candidate_infeasible"] = True
        telemetry["failure_reason"] = "candidate_infeasible:sentence_boundary"
        return {"partition": None, "telemetry": telemetry,
                "reason": "candidate_infeasible:sentence_boundary",
                "blocks": []}

    if not items:
        telemetry["failure_reason"] = "no_items"
        return {"partition": None, "telemetry": telemetry, "reason": "no_items",
                "blocks": []}

    blocks = cluster_windows(llm, items, config, batch_token_limit=window,
                             telemetry=telemetry)
    if blocks is None:
        # 解析失败：判无效，**不把整批当作一块**（修 #2）
        telemetry["candidate_invalid"] = True
        telemetry["failure_reason"] = "segment_parse_failed"
        return {"partition": None, "telemetry": telemetry,
                "reason": "segment_parse_failed", "blocks": []}

    telemetry["blocks_raw"] = len(blocks)
    # topic 标签一致性：重复率（同一标签复用 = 术语稳定）与相邻重复率（相邻同标签
    # 一般说明该处不该切，是 repair 兜出来的）
    labels = [b.topic for b in blocks]
    telemetry["topic_distinct"] = len(set(labels))
    telemetry["topic_repeat_rate"] = round(
        1 - len(set(labels)) / max(len(labels), 1), 4)
    telemetry["topic_adjacent_duplicate_rate"] = round(
        sum(1 for a, b in zip(labels, labels[1:]) if a == b) / max(len(labels) - 1, 1), 4)
    depth_hist: dict[str, int] = {}
    for b in blocks:
        d = 1 if b.children else 0
        depth_hist[str(d)] = depth_hist.get(str(d), 0) + 1
    telemetry["nesting_hist"] = depth_hist
    telemetry["nesting_max"] = 1 if any(b.children for b in blocks) else 0

    cuts, dropped = _cuts_from_blocks(items, blocks)
    if dropped:
        telemetry["cuts_dropped_nonmono"] = dropped
    if not cuts:
        telemetry["blocks_final"] = 1
        telemetry["k_raw"] = 1
        # 一块 = 无可比边界，交由上层按"无边界"处理（不给分）
        part = partition_from_cuts(doc, [], candidate="c3_topic",
                                   token_limit=limit, unit_table=structural_units(doc),
                                   snap_to_units=False, representation="topic",
                                   meta={"c3_topic": blocks[0].topic if blocks else ""})
        telemetry["k_final"] = part.k
        return {"partition": part, "telemetry": telemetry, "reason": "",
                "blocks": [b.to_dict() for b in blocks]}

    cap = k_cap if k_cap is not None else max(2, 2 * math.ceil(
        max(estimate_tokens(doc.content_md), 1) / max(limit, 1)))
    telemetry["k_cap"] = cap
    # 触顶合并：优先合并**同名相邻块**（合并后 topic 仍自洽），否则最短相邻对
    if len(cuts) + 1 > cap:
        nodup_cuts, merges = _clamp_cuts(cuts, labels, cap)
        telemetry["k_clamped"] = True
        telemetry["k_clamp_merges"] = merges
        telemetry["k_ceiling_violated"] = True
        cuts = nodup_cuts
    telemetry["k_ceiling_violated"] = len(cuts) + 1 > cap

    part = partition_from_cuts(doc, cuts, candidate="c3_topic",
                               token_limit=limit,
                               unit_table=structural_units(doc),
                               snap_to_units=False, representation="topic",
                               meta={"c3_window_tokens": window})
    labels_by_chunk = _assign_labels(part.chunks, blocks, items)
    for ch in part.chunks:
        info = labels_by_chunk.get(id(ch), {})
        ch.meta = dict(ch.meta or {})
        ch.meta["topic"] = info.get("topic", "")
        ch.meta["topic_block_index"] = info.get("block_index", -1)
        if info.get("inherited"):
            ch.meta["topic_inherited"] = True
        if info.get("sub_topics"):
            ch.meta["sub_topics"] = info["sub_topics"]
    telemetry["k_from_blocks"] = len(blocks)
    telemetry["k_final"] = part.k
    telemetry["cuts_dropped_too_short"] = part.meta.get("cuts_dropped_too_short") or []
    telemetry["chunks_without_own_block_start"] = sum(
        1 for ch in part.chunks if ch.meta.get("topic_inherited"))
    # topic 标签与结构标题的一致率：只统计"块首正好是一个结构化标题"的块，
    # 这是可核对的事实（标签体系与文档自己的标题体系是否对齐）。
    heads = 0
    aligned = 0
    for b in blocks:
        first = items[b.start]
        if first.kind == "heading_merged" and first.text.lstrip().startswith("#"):
            heads += 1
            head_txt = first.text.lstrip().lstrip("#").strip()
            if any(tok and tok in head_txt for tok in re.split(r"[、，,/ ]", b.topic)):
                aligned += 1
    telemetry["heading_aligned_blocks"] = heads
    telemetry["heading_label_aligned"] = aligned
    telemetry["heading_label_aligned_rate"] = round(aligned / heads, 4) if heads else 0.0

    # 超长处理分两步，顺序固定：**先按子块边界**（模型给的两级结构才真正生效，修 #4），
    # 再对剩下的按句子/换行机械兜底。子块边界也是 item 起点，故仍不会切开表格。
    if any(estimate_tokens(c.text) > limit for c in part.chunks):

        def _block_is_oversize(b: Any) -> bool:
            """**这个块自己**是否超 T_max —— 不是"全文有没有超"。

            实测事故（`提前结清处理流程` / c3@700）：只要全文有一块超限就直接开这一步，
            而 `child_cuts` 取的是**所有块的子块边界**。于是「三、注意事项」这个
            513 字（约 250 token，远不到 700）的单块被拆成 3 块（181/176/156 字），
            三块的 topic 标签还都是「注意事项」—— 用户一眼就看出来了。
            正确的条件只能是"这个块自己超了"，否则子块边界没有理由生效。
            """
            span = doc.content_md[items[b.start].start:items[b.end].end]
            return estimate_tokens(span) > limit

        child_cuts = [items[kid.end + 1].start
                      for b in blocks if b.children and _block_is_oversize(b)
                      for kid in b.children[:-1]
                      if kid.end + 1 < len(items)]
        child_cuts = [c for c in child_cuts if 0 < c < len(doc.content_md)]
        if child_cuts:
            sub = partition_from_cuts(doc, sorted(set(part.meta["cuts_used"])
                                                 | set(child_cuts)),
                                      candidate="c3_topic", token_limit=limit,
                                      unit_table=structural_units(doc),
                                      snap_to_units=False, representation="topic",
                                      oversize_split=False,
                                      meta={"c3_window_tokens": window})
            if sub.k > part.k:
                telemetry["oversize_split_by_children"] = sub.k - part.k
                part = sub
        part, oversize = split_oversize_partition(doc, part, token_limit=limit)
        telemetry["oversize_splits"] = oversize
        labels_by_chunk = _assign_labels(part.chunks, blocks, items)
        for ch in part.chunks:
            info = labels_by_chunk.get(id(ch), {})
            ch.meta = dict(ch.meta or {})
            ch.meta["topic"] = info.get("topic", "")
            ch.meta["topic_block_index"] = info.get("block_index", -1)
            if info.get("inherited"):
                ch.meta["topic_inherited"] = True
            if info.get("sub_topics"):
                ch.meta["sub_topics"] = info["sub_topics"]
        telemetry["chunks_without_own_block_start"] = sum(
            1 for ch in part.chunks if ch.meta.get("topic_inherited"))
    telemetry["k_with_oversize_split"] = part.k
    return {"partition": part, "telemetry": telemetry, "reason": "",
            "blocks": [b.to_dict() for b in blocks]}


def _clamp_cuts(cuts: Sequence[int], labels: Sequence[str],
                cap: int) -> tuple[list[int], int]:
    """K 触顶时合并相邻块：优先合并**同名相邻块**（合并后 topic 自洽），否则最短对。"""
    work = list(cuts)
    merges = 0
    while len(work) + 1 > cap and work:
        # 同名相邻块的下标
        idx = next((i for i in range(len(labels) - 1)
                    if labels[i] == labels[i + 1]), None)
        if idx is None:
            # 最短相邻块：按块长（相邻切点差）最小者合并
            bounds = [0] + work + [math.inf]
            spans = [(bounds[i + 1] - bounds[i], i) for i in range(len(work))]
            shortest = min(spans, key=lambda t: (t[0], t[1]))[1]
            work.pop(shortest)
        else:
            work.pop(min(idx, len(work) - 1))
        merges += 1
    return work, merges