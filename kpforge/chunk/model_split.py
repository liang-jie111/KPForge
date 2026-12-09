"""c2_model_split：全局让模型自己决定切点，K 也由模型自己定。

## 三个关键决定（都是被前人的坑逼出来的）

**1. 主格式沿用 QChunker 原生 `<chunk>head[MASK]tail</chunk>`。**

模型不擅长算字符偏移，但很擅长**逐字抄一小段**。所以让它给"切点前一小段 + 切点后
一小段"，由我们在原文里**定位**这两个锚点算出偏移 —— 位置算术交给代码，不交给模型。
格式沿用原生形态还有一个现实理由：`qchunker-3B` 是在这个格式上微调的，将来若要换
成它，输出格式不用改（"不要改变输出格式"是那条硬约束）。

**2. K 由模型自己定，只用硬上界兜底。**

不做"让 K 落在区间内"的软控制（那需要给模型一个目标 K，等于把自由度又收回去了）。
唯一约束是 $K_{cap} = 2\\lceil L/T_{max}\\rceil$：超过就**机械合并最短相邻对**，
并置 `k_clamped=true`。这是兜底，不是策略。

**3. 大纲不外化。**

`<THINK>` 里让模型先写脉络（`question_outline`），这**只进快照**，绝不进 partition、
绝不进 chunk 文本、绝不传给下游。它是模型的草稿纸，不是文档的一部分。唯一的例外是
超长文档的 `c2_form="outline_guided"`：那时 `doc_outline` 必须落盘 —— 因为它被切成
多次调用共用，不落盘就无法复现；这是设计里明确区分的两种大纲。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..core.types import ToolErrorCode, fail
from .structural import (
    Partition, deco_start, estimate_tokens, partition_from_cuts,
    section_heading_units, split_oversize_partition, structural_units,
)

CUT_MARKER = "[MASK]"
# QChunker 原生：<chunk>head[MASK]tail</chunk>
# **闭合标签必须容忍缺失**：实测 35B 模型第一次就输出了 `<chunk>` + 整篇原文、
# 却没有 `</chunk>`，于是 findall 一条都取不到 —— 一个格式问题被静默吞成了
# "没有锚点"。现在未闭合的块取到下个 `<chunk>` 或文末，并记 `unterminated_chunk`。
_CHUNK_RE = re.compile(r"<chunk>([\s\S]*?)(?:</chunk>|(?=<chunk>)|$)", re.I)
_THINK_RE = re.compile(r"<think[^>]*>(.*?)</think\s*>", re.S | re.I)
# 容错：模型没照格式写时的常见变体
_FALLBACK_SEPS = ("[MASK]", "⟪MASK⟫", "⟪CUT⟫", "[CUT]", "<MASK>", "|||", "｜｜")
_LABEL_RE = re.compile(
    r"(?:前|前文|before|head)\s*[：:]\s*(.+)", re.I)
_TAIL_RE = re.compile(r"(?:后|后文|after|tail)\s*[：:]\s*(.+)", re.I)

MIN_ANCHOR_CHARS = 4        # 更短的锚点不具辨识度，直接判不可定位
MAX_MATCH_REPORTS = 20


# --------------------------------------------------------------------- parse --
@dataclass
class SplitAnchor:
    head: str
    tail: str
    raw: str = ""
    inferred: bool = False        # True = 模型漏了 [MASK]，切点位置是推断出来的

    def to_dict(self) -> dict[str, Any]:
        return {"head_chars": len(self.head), "tail_chars": len(self.tail)}


@dataclass
class ParsedSplit:
    outline: str = ""
    anchors: list[SplitAnchor] = field(default_factory=list)
    format_used: str = ""
    outline_source: str = "none"     # "think" | "leading_prose" | "none"
    problems: list[str] = field(default_factory=list)


_HEADING_AT = re.compile(r"\n(?=#+\s)")


def _infer_split(block: str) -> tuple[str, str] | None:
    """模型漏了 `[MASK]` 时推断切点位置。

    实测最常见的失败模式就是这个：模型把切点两侧的原文直接连在一起送进 `<chunk>`。
    这时**不能凭空猜**一个位置，但可以按它自己声称的切分依据（章节标题）反推：
      * 块内最后一个 Markdown 标题起点 -> 那里就是切点（它说的是"切在章节边界"）
      * 否则退到最后一段空行
      * 都没有 -> 返回 None，交给上层判 unresolved
    推断出来的锚点必须带 `inferred` 标记，让报告能区分"照格式给的"与"推断来的"。
    """
    hits = [m.start() for m in _HEADING_AT.finditer(block)]
    if hits:
        pos = hits[-1]
        return block[:pos].strip(), block[pos:].strip()
    pos = block.rfind("\n\n")
    if 0 < pos < len(block) - 2:
        return block[:pos].strip(), block[pos:].strip()
    return None


def parse_model_output(raw: str) -> ParsedSplit:
    """从模型输出里取出大纲与切点锚。**解析失败不返回空成功**，由调用方判失败。"""
    text = raw or ""
    outline = ""
    outline_source = "none"
    m = _THINK_RE.search(text)
    if m:
        outline = m.group(1).strip()
        outline_source = "think"
        text = _THINK_RE.sub("", text, count=1)

    anchors: list[SplitAnchor] = []
    fmt = ""
    fallback_problems: list[str] = []
    blocks = _CHUNK_RE.findall(text)
    unterminated = sum(1 for m in _CHUNK_RE.finditer(text)
                       if "</chunk>" not in m.group(0).lower())
    if blocks:
        fmt = "chunk_mask"
        if unterminated:
            fallback_problems.append(
                f"{unterminated}/{len(blocks)} <chunk> block(s) missing </chunk> "
                f"(parsed to the next <chunk> or end of output)")
        for block in blocks:
            for sep in _FALLBACK_SEPS:
                if sep in block:
                    head, _, tail = block.partition(sep)
                    anchors.append(SplitAnchor(head=head.strip(), tail=tail.strip(),
                                               raw=block.strip()))
                    break
            else:
                inferred = _infer_split(block)
                if inferred is None:
                    fallback_problems.append(
                        "chunk block without a separator and no unambiguous "
                        "split point")
                    continue
                head, tail = inferred
                anchors.append(SplitAnchor(head=head, tail=tail,
                                           raw=block.strip(), inferred=True))
    if not anchors:
        # 变体 1：任意分隔符单行
        for line in text.splitlines():
            for sep in _FALLBACK_SEPS:
                if sep in line:
                    head, _, tail = line.partition(sep)
                    head = re.sub(r"^[-*\d.\s]+", "", head)
                    tail = re.sub(r"</?[a-z]+>", "", tail).strip()
                    if head.strip() and tail.strip():
                        anchors.append(SplitAnchor(head=head.strip(),
                                                   tail=tail.strip(), raw=line))
                        fmt = fmt or "line_sep"
                        break
    if not anchors:
        # 变体 2：`前：…` / `后：…` 成对出现
        pending: str | None = None
        for line in text.splitlines():
            mh = _LABEL_RE.search(line)
            mt = _TAIL_RE.search(line)
            if mh:
                pending = mh.group(1).strip()
            elif mt and pending:
                anchors.append(SplitAnchor(head=pending, tail=mt.group(1).strip(),
                                           raw=line))
                fmt = fmt or "head_tail_labels"
                pending = None
        if anchors:
            fmt = "head_tail_labels"

    if not outline:
        # 实测：Qwen3.5-35B-A3B 并不总是照 `<think>` 标签写，而是把脉络作为开头散文
        # 直接放在第一个 <chunk> 之前。那段散文就是它的草稿纸 —— 收下、标来源，
        # 但同样**只进快照不进正文**。
        cut_at = text.find("<chunk>")
        head_prose = (text[:cut_at] if cut_at >= 0 else text).strip()
        head_prose = re.sub(r"</?(?:think|chunk|mask)[^>]*>", "", head_prose).strip()
        if len(head_prose) >= 12 and len(head_prose) <= 2000:
            outline = head_prose
            outline_source = "leading_prose"

    problems: list[str] = list(fallback_problems)
    for idx, a in enumerate(anchors, start=1):
        if len(a.head) < MIN_ANCHOR_CHARS and len(a.tail) < MIN_ANCHOR_CHARS:
            problems.append(f"anchor {idx}: both head and tail shorter than "
                            f"{MIN_ANCHOR_CHARS} chars, not locatable")
    return ParsedSplit(outline=outline, anchors=anchors,
                       format_used=fmt or "unparsed",
                       outline_source=outline_source, problems=problems)


def detect_verbatim_echo(raw: str, source: str, *, min_chars: int = 120,
                         min_ratio: float = 0.15) -> dict[str, Any]:
    """检测**模型把原文抄了一遍**这种退化输出。

    这不是格式问题，是模型没做事：它把整篇文档装进 `<chunk>` 里原样返回。
    实测 35B 模型第一次就这么干了（6203 字、0 个 `[MASK]`）。如果只把它记成
    "没有锚点"，下一个看报告的人会去查解析器，而真正该改的是提示词/模型。

    判据用**可核对的事实**：最长的一段"与原文逐字相同"有多长，占原文多少比例。
    """
    import difflib

    src = re.sub(r"\s+", "", source or "")
    if not raw or not src:
        return {"is_echo": False, "longest_verbatim": 0, "ratio": 0.0}
    body = _CHUNK_RE.sub(lambda m: m.group(1), raw)
    body = re.sub(r"</?(?:think|chunk|mask)[^>]*>", " ", body, flags=re.I)
    body = re.sub(r"\s+", "", body)
    if not body:
        return {"is_echo": False, "longest_verbatim": 0, "ratio": 0.0}
    blocks = difflib.SequenceMatcher(None, body, src, autojunk=False
                                     ).find_longest_match(
        0, len(body), 0, len(src))
    longest = blocks.size
    ratio = round(longest / max(1, len(src)), 4)
    # 「抄全文」必须**又长又占比大**才判：只用一个绝对长度阈值会被长锚点误伤。
    # 实测（带图片转录的 `.doc`）：模型给出的锚点里有一段 171 字与原文逐字相同
    # （占全文 5%，那是锚点不是抄写），旧判据 `longest>=120` 直接判成 echo，
    # 把 4 个锚点全丢 -> c2 连续 4 次失败、零切点。真正的抄全文是"整篇装进
    # `<chunk>`"（实测 6000+ 字、占比接近 1），两者用 ratio 分得开。
    return {"is_echo": longest >= min_chars and ratio >= min_ratio,
            "longest_verbatim": longest, "ratio": ratio,
            "min_chars": min_chars, "min_ratio": min_ratio}


# ------------------------------------------------------------------- alignment --
def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """去掉所有空白，并记录归一化后每个位置对应的原始位置。"""
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        chars.append(ch)
        index.append(i)
    return "".join(chars), index


def _find_all(haystack: str, needle: str) -> list[int]:
    out: list[int] = []
    start = 0
    while True:
        pos = haystack.find(needle, start)
        if pos < 0:
            return out
        out.append(pos)
        if len(out) > 500:            # 防御：病态输入
            return out
        start = pos + 1


@dataclass
class Alignment:
    pos: int | None
    level: str            # L1..L5 或 unresolved
    matches: int = 0
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.pos is not None


def align_anchor(text: str, anchor: SplitAnchor, *,
                 expected_min: int = 0, expected_pos: int | None = None,
                 max_gap: int = 12) -> Alignment:
    """把 head/tail 锚点定位成字符偏移，**五级降级**，每级都会记下来用了哪级。

    级别（顺序即优先级）：
      L1 精确配对唯一            head+tail 相邻且只出现一次
      L2 精确配对多重            出现多次 -> 取离期望位置最近的（仍须单调）
      L3 归一化配对              去掉空白后在归一化文本里找，再映射回原偏移
      L4 仅 head 锚定            配对失败但 head 唯一 -> 切在 head 末尾
      L5 仅 tail 锚定            配对失败但 tail 唯一 -> 切在 tail 开头

    五级全失败就是 unresolved：**返回 None，不猜一个位置**。猜错位置的代价比失败大得多
    —— 它会静默产出一个切在句子中间的候选，而所有下游指标都看不出这一点。
    """
    head = (anchor.head or "").strip()
    tail = (anchor.tail or "").strip()
    if not head and not tail:
        return Alignment(None, "unresolved", note="empty anchor")

    # ---- L1 / L2：精确配对 ----
    if head and tail:
        hits: list[int] = []
        pair = head + tail
        for pos in _find_all(text, pair):
            hits.append(pos + len(head))
        if not hits:
            # head 与 tail 之间允许有小段空白/换行
            for pos in _find_all(text, head):
                after = pos + len(head)
                window = text[after:after + max_gap]
                gap = len(window) - len(window.lstrip())
                if text[after + gap:after + gap + len(tail)] == tail:
                    hits.append(after + gap)
        if hits:
            # 单调性是硬约束：落在上一切点之前的匹配一律不接受，唯一匹配也不行。
            # 否则 `expected_min` 就成了摆设，而 L1 会返回一个调用方已经否掉的位置。
            cands = [p for p in hits if p >= expected_min]
            if not cands:
                return Alignment(None, "L1_exact_pair", len(hits),
                                 note="anchor overlaps or precedes the previous "
                                      "boundary (non-monotonic)")
            if len(cands) == 1:
                return Alignment(cands[0], "L1_exact_pair", 1)
            pick = min(cands, key=lambda p: abs(p - (expected_pos
                                                     if expected_pos is not None
                                                     else p)))
            return Alignment(pick, "L2_exact_pair_multi", len(cands),
                             note=f"{len(cands)} matches, picked nearest to expectation")

    # ---- L3：归一化配对 ----
    norm_text, norm_map = _norm_with_map(text)
    for needle, tag in ((head + tail, "pair"), (head, "head"), (tail, "tail")):
        if not needle:
            continue
        norm_needle, _ = _norm_with_map(needle)
        if len(norm_needle) < MIN_ANCHOR_CHARS:
            continue
        hits = _find_all(norm_text, norm_needle)
        if hits:
            cands = []
            for h in hits:
                if tag == "pair":
                    cut_norm_idx = h + _norm_len(head)
                elif tag == "head":
                    cut_norm_idx = h + len(norm_needle)
                else:
                    cut_norm_idx = h
                if cut_norm_idx >= len(norm_map):
                    cut_norm_idx = len(norm_map) - 1
                orig = norm_map[cut_norm_idx]
                if orig >= expected_min:
                    cands.append(orig)
            if cands:
                pick = min(cands, key=lambda p: abs(
                    p - (expected_pos if expected_pos is not None else p)))
                return Alignment(pick, "L3_normalized_pair", len(hits),
                                 note=f"matched after whitespace normalisation ({tag})")

    # ---- L4：仅 head ----
    if head:
        hits = _find_all(text, head)
        cands = [p + len(head) for p in hits if p + len(head) >= expected_min]
        if len(cands) == 1:
            return Alignment(cands[0], "L4_head_anchor", 1)
        if cands:
            return Alignment(min(cands, key=lambda p: abs(
                p - (expected_pos if expected_pos is not None else p))),
                "L4_head_anchor", len(cands),
                note=f"{len(cands)} head matches")

    # ---- L5：仅 tail ----
    if tail:
        hits = _find_all(text, tail)
        cands = [p for p in hits if p >= expected_min]
        if len(cands) == 1:
            return Alignment(cands[0], "L5_tail_anchor", 1)
        if cands:
            return Alignment(min(cands, key=lambda p: abs(
                p - (expected_pos if expected_pos is not None else p))),
                "L5_tail_anchor", len(cands),
                note=f"{len(cands)} tail matches")

    return Alignment(None, "unresolved", 0,
                     note="no level resolved the anchor within the monotonic bound")


def _norm_len(text: str) -> int:
    return len(_norm_with_map(text)[0])


# ---------------------------------------------------------------------- prompts --
_SYSTEM = (
    "你是文档结构切分器。你只做一件事：在原文中选出若干切分点，使每个片段成为"
    "一个完整、自足、可独立检索的知识块。你不改写、不摘要、不翻译原文。"
)

def _format_rules(max_tokens: int, k_ceiling: int | None = None) -> str:
    """格式约束。`max_tokens` 是**片段大小上限**，不是 K —— K 由模型自己定。

    第 5、6 条是补上的，来自一次真实事故：模型把切点放在
    `2、使用提前结清AI助手的场景（20261009更）：` 这行的**最后一个字符之后**，
    下一块以一个孤零零的 `：` 开头；另外它把文档大标题单独切成了一块。
    程序侧也加了修复（切点必须落在单元边界 / 不许切出纯标题块），但那属于兜底：
    prompt 说清楚，模型的切点质量才是真的提高，兜底只是最后一道闸。
    """
    ceiling = _ceiling_clause(k_ceiling)
    return f"""输出格式（严格遵守）：

<think>
（先写 3~6 行：这篇文档的主题脉络、按什么维度分段、大致切几处。这段只给你自己看。）
</think>
<chunk>切分点前原文的最后 10~20 字{CUT_MARKER}切分点后原文的最前 10~20 字</chunk>
<chunk>…{CUT_MARKER}…</chunk>

硬性要求：
1. `{CUT_MARKER}` 左侧必须是从原文**逐字复制**的一段结尾，右侧必须是从原文**逐字复制**
   的一段开头。不得改写、不得补标点、不得省略字词、不得加省略号。
2. 每个 `<chunk>` 代表**一个**切分点。切分点的数量由你自己判断，不要求固定个数。
3. 不要在全文最开头或最结尾设切分点（首尾由程序自动补齐）。
4. 优先切在主题切换处（章节、条款组、话题转向）；不要切在一句话中间、
   不要把同一条款的正文与并列项拆散。
5. **切点必须落在行首**：`{CUT_MARKER}` 右侧那段文字要从**一行的第一个字**开始。
   不要从一行中间下刀 —— 尤其不要把编号小标题（`2、xxx场景：`）切掉尾巴，
   让下一块以 `：` 或半句话开头。
6. **名字跟着内容走**：
   * 文档大标题不要单独成一块（它没有正文，自成一块什么知识也没有）；
   * 编号小标题 / 章节标题要与它下面的表格、列表、并列项留在**同一片段**里；
   * **一组编号并列项（`1、` `2、` `3、`…）整组留在同一片段**。确实太长必须切时，
     也只在条目**之间**切 —— 切完下一块开头是"3、…"，读者不知道这是谁的第 3 条。
7. 单个片段目标不超过约 {max_tokens} token；超过就说明你切得太少。
   **片段同样不宜过短**：除确实该独立的短条款外，不要短于约 {max_tokens // 4} token。
   不要在每个小标题处都切一刀 —— 小标题通常属于同一章节，应留在同一片段内。
8. 只输出上面的格式，不要额外解释、不要使用 ``` 代码块。{ceiling}
9. **绝对不要把原文抄回来**。你只输出切分点，每个 `<chunk>` 里只有切点两侧各
   10~20 字，**不要输出任何完整的段落、章节或表格**。如果切点很多，宁可少切几处。
   整个输出应当只有十几行，超过 60 行一定是你抄了原文 —— 那是错的。

正确的输出示例（只有两行 `<chunk>`，一个切点一行）：
<chunk>若已结束停催/停拨[MASK]### 三、停催标准</chunk>
<chunk>（20251229更）[MASK]| 投诉渠道 | 场景 |</chunk>"""


def _ceiling_clause(k_ceiling: int | None) -> str:
    """K 上界**可以告诉模型**，因为它本来就是公开的硬约束（K_cap）。

    这不等于给模型指定目标 K：只说"不许超过"，切几刀仍由它自己判断。
    反过来，不告诉它、等它切多了再机械合并，会把章节糊在一起 —— 实测过。
    """
    if k_ceiling is None:
        return ""
    return (f"\n10. 本次切分点数量**不得超过 {max(1, k_ceiling)} 处**（这是硬上界）。"
            f"请优先保留最重要的主题切换点。\n")


def build_full_prompt(doc_text: str, *, max_tokens: int,
                      k_ceiling: int | None = None) -> str:
    """整篇一次切分。只在文档放得进上下文时使用。"""
    return (
        f"{_SYSTEM}\n\n{_format_rules(max_tokens, k_ceiling)}\n"
        f"--- 原文开始 ---\n{doc_text}\n--- 原文结束 ---\n\n"
        "现在输出你的切分。"
    )


def build_strict_prompt(doc_text: str, *, max_tokens: int,
                        k_ceiling: int | None = None,
                        echo_ratio: float = 0.0) -> str:
    """退化输出后的重问。**点名上一版做错了什么**，而不是同一句话再问一遍。

    实测：模型第一次把 44% 的原文逐字抄进了一个 `<chunk>`。同一提示词重问只会
    再抄一遍（温度 0.1 几乎确定性），所以这里换措辞并给出"抄了原文"这个具体指控。
    """
    tail = (f"\n上一版输出里有 {echo_ratio:.0%} 的内容是对原文的逐字复制，那不是切分，"
            f"是抄写。" if echo_ratio > 0 else "")
    return (
        f"{_SYSTEM}\n\n{_format_rules(max_tokens, k_ceiling)}\n{tail}\n"
        f"--- 原文开始 ---\n{doc_text}\n--- 原文结束 ---\n\n"
        "现在只输出 `<chunk>head[MASK]tail</chunk>` 这种行，一行一个切分点。"
        "不要输出原文，不要输出章节正文。"
    )


def build_segment_prompt(segment_text: str, *, outline: str, seg_index: int,
                         seg_total: int, max_tokens: int,
                         k_ceiling: int | None = None) -> str:
    """超长文档的分段切分：带上全局大纲，避免各段各自为政。"""
    return (
        f"{_SYSTEM}\n\n你正在处理一篇长文档的第 {seg_index}/{seg_total} 段。"
        f"下面是**全文**的主题大纲（供你保持前后一致），随后是本段原文。\n"
        f"--- 全文大纲开始 ---\n{outline}\n--- 全文大纲结束 ---\n\n"
        f"{_format_rules(max_tokens, k_ceiling)}\n"
        f"--- 本段原文开始 ---\n{segment_text}\n--- 本段原文结束 ---\n\n"
        "只在本段内部选切分点（不要切在本段最开头或最结尾）。现在输出你的切分。"
    )


# ------------------------------------------------------------------ outline --
def build_doc_outline(units: Sequence[dict[str, Any]], *, max_chars: int = 4000,
                      per_item_chars: int = 60) -> str:
    """从物理结构抽 `doc_outline`（确定性、零成本）。

    超长文档才需要它，且它**必须落盘**：多段调用共用一个大纲，不落盘就无法复现。
    这也是设计里 `question_outline`（模型草稿、不外化）与 `doc_outline`（外化、必须持久化）
    的区别所在。
    """
    lines: list[str] = []
    for unit in units:
        if unit.get("kind") != "heading":
            continue
        level = int(unit.get("level") or 1)
        text = str(unit.get("text") or "").strip()
        if not text:
            continue
        lines.append(f"{'#' * min(level, 3)} {text[:per_item_chars]}")
        if sum(len(x) for x in lines) > max_chars:
            lines.append("…（大纲已截断）")
            break
    if not lines:
        # 没有标题结构时退回"每 N 单元取首句"，否则长文档分段就没有全局视角
        for i, unit in enumerate(units):
            if i % 8 != 0:
                continue
            first = str(unit.get("text") or "").strip()
            if first:
                lines.append(f"- [{i}] {first[:per_item_chars]}")
            if len(lines) >= 40:
                break
    return "\n".join(lines)


def segment_by_tokens(units: Sequence[dict[str, Any]], *, budget: int) -> list[tuple[int, int]]:
    """把单元序列按 token 预算切成若干连续段（返回 char 区间列表）。"""
    if not units:
        return []
    spans: list[tuple[int, int]] = []
    start = units[0]["start"]
    acc = 0
    for unit in units:
        tok = estimate_tokens(str(unit.get("text") or ""))
        if acc and acc + tok > budget:
            spans.append((start, int(unit["start"])))
            start = int(unit["start"])
            acc = 0
        acc += tok
    spans.append((start, int(units[-1]["end"])))
    return spans


# --------------------------------------------------------------------- clamp --
def clamp_k(part: Partition, *, k_cap: int) -> tuple[Partition, dict[str, Any]]:
    """K 超过上界时**机械合并最短相邻对**，直到满足为止。

    为什么是"最短相邻对"而不是"最大块并进去"：后者会放大已经超长的块，
    与 T_max 的初衷相反。合并必须可解释、可复算，这里不做任何"智能"选择。
    """
    info: dict[str, Any] = {"k_cap": k_cap, "k_before": part.k,
                            "merges": 0, "clamped": False}
    chunks = list(part.chunks)
    if part.k <= k_cap or k_cap <= 0:
        info["k_after"] = part.k
        return part, info

    while len(chunks) > k_cap:
        best_idx, best_size = None, None
        for i in range(len(chunks) - 1):
            size = estimate_tokens(chunks[i].text + chunks[i + 1].text)
            if best_size is None or size < best_size:
                best_idx, best_size = i, size
        assert best_idx is not None
        a, b = chunks[best_idx], chunks[best_idx + 1]
        merged = type(a)(
            chunk_id=a.chunk_id, start=a.start, end=b.end,
            text=a.text + b.text, unit_from=a.unit_from, unit_to=b.unit_to,
            boundary_kind="k_clamp_merge",
            meta={"merged_from": [a.chunk_id, b.chunk_id]})
        chunks = chunks[:best_idx] + [merged] + chunks[best_idx + 2:]
        info["merges"] += 1

    for idx, chunk in enumerate(chunks, start=1):
        chunk.chunk_id = idx
    info["k_after"] = len(chunks)
    info["clamped"] = True
    out = Partition(candidate=part.candidate, representation=part.representation,
                    chunks=chunks, meta={**part.meta, "k_clamp": info})
    return out, info


_ATOMIC_UNIT_KINDS = {"table", "table_atomic", "code", "codeblock"}
_PIPE_LINE = re.compile(r"^\s*\|")


def _table_span_at(text: str, pos: int) -> tuple[int, int] | None:
    """`pos` 落在表格行区间里则返回该区间，否则 None。

    **不能只看单元 kind**：docx 解析把整张表产成一个 `table` 块，而 md/txt 解析
    把表格的**每一行**都当成一个独立 paragraph —— 同一份表格在两条解析路径上的
    单元粒度不同。若只按 kind 判，md 语料上表格保护会整体失效（实测就是失效的）。
    所以这里直接从文本认"连续的 | 行"，与解析路径无关。
    """
    lines = text.splitlines(keepends=True)
    offsets, cur = [], 0
    for line in lines:
        offsets.append((cur, cur + len(line), line))
        cur += len(line)
    idx = None
    for i, (a, b, line) in enumerate(offsets):
        if a <= pos < b:
            idx = i
            break
    if idx is None or not _PIPE_LINE.match(offsets[idx][2]):
        return None
    lo = idx
    while lo > 0 and _PIPE_LINE.match(offsets[lo - 1][2]):
        lo -= 1
    hi = idx
    while hi + 1 < len(offsets) and _PIPE_LINE.match(offsets[hi + 1][2]):
        hi += 1
    # 至少 2 行才算表格（单行 |x| 可能是正文里的竖线）
    if hi == lo:
        return None
    # 右边缘去掉行尾换行：切点应落在最后一行**内容之后**，而不是空行之后，
    # 这样它与单元 end 的口径一致（docx/md 两条路径都一样）。
    end = offsets[hi][1]
    while end > offsets[lo][0] and text[end - 1] in "\r\n":
        end -= 1
    return offsets[lo][0], end


def guard_atomic_units(doc: Any, cuts: Sequence[int],
                       units: Sequence[dict[str, Any]], *,
                       min_chunk_chars: int = 24,
                       ) -> tuple[list[int], dict[str, Any]]:
    """把落在**原子结构内部**的切点推到边缘，推不动就丢弃并记原因。

    设计里"严禁切开表格"是硬规则（切开就丢表头、破坏行结构）。但 c2 让模型自己
    选位置，实测它就会把切点切在一张 3641 字的大表格中间 —— 而且这种缺陷在所有
    下游指标上都看不出来（每块都有内容、LI 也照算），只有结构核查能发现。
    所以必须在这里拦，并把处理方式写进 telemetry。

    推哪一边：优先"离得近的那条边"；若那一边会造出一个过短的块，就用另一边；
    两边都不行就丢这个切点。**不猜第三种位置**。
    """
    text = doc.content_md
    text_len = len(text)
    info = {"snapped": 0, "dropped": [], "detail": []}
    keep: list[int] = []
    for c in sorted({int(x) for x in cuts}):
        span = _table_span_at(text, c)
        host_kind = "table"
        if span is None:
            unit = next((u for u in units
                         if u["kind"] in _ATOMIC_UNIT_KINDS
                         and u["start"] < c < u["end"]), None)
            if unit is None:
                keep.append(c)
                continue
            span = (int(unit["start"]), int(unit["end"]))
            host_kind = unit["kind"]
        left, right = span
        candidates = ([left] if left > 0 else []) + [right]
        chosen = None
        for edge in sorted(candidates, key=lambda e: (abs(e - c), e)):
            prev = keep[-1] if keep else 0
            if edge - prev < min_chunk_chars:
                continue
            if 0 < edge < text_len and edge not in keep:
                chosen = edge
                break
        if chosen is None:
            info["dropped"].append({"pos": c, "unit": host_kind,
                                    "note": "no edge keeps both chunks >= min_chunk_chars"})
            continue
        keep.append(chosen)
        info["snapped"] += 1
        info["detail"].append({"raw": c, "used": chosen, "unit": host_kind})
    return sorted(keep), info


# ---------------------------------------------------------------- orchestrator --
def c2_split(llm: Any, doc: Any, *, config: Any,
             form: str = "auto", token_limit: int | None = None,
             k_cap: int | None = None,
             seed_section_cuts: bool = True,
             section_level_max: int | None = None) -> dict[str, Any]:
    """跑一次 c2。返回 {"partition": Partition, "telemetry": {...}}。

    失败时 raise（`fail(...)`）；**不返回一个看起来正常的空划分**。
    """
    if llm is None or not hasattr(llm, "chat"):
        raise fail(code=ToolErrorCode.UNSUPPORTED,
                   message="c2 needs an LLM client with .chat()")
    limit = token_limit or config.chunk_token_limit
    units = structural_units(doc)
    doc_tokens = estimate_tokens(doc.content_md)
    cap = k_cap if k_cap is not None else max(2, 2 * math.ceil(
        max(doc_tokens, 1) / max(limit, 1)))

    if form not in ("auto", "full", "outline_guided"):
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"unknown c2 form: {form}")
    use_guided = (form == "outline_guided"
                  or (form == "auto" and doc_tokens > config.llm_c2max_tokens))

    telemetry: dict[str, Any] = {
        "c2_form": "outline_guided" if use_guided else "full",
        "doc_tokens": doc_tokens,
        "k_cap": cap,
        "token_limit": limit,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "outline_chars": 0,
        "outline_externalized": False,
        "seeded_section_cuts": [],
        "section_level_max": 0,
        "heading_levels_present": {},
        "cuts_model": [],
        "anchors_total": 0,
        "anchors_aligned": 0,
        "align_levels": {},
        "unresolved": [],
        "parse_problems": [],
        "doc_outline_persisted": False,
        # 形状要稳定：没触发的分支也留字段，免得消费方靠 .get 猜语义
        "outline_source": "none",
        "repair_retry": False,
        "repair_adopted": False,
        "k_raw": 0,
        "k_final": 0,
        "k_with_oversize_split": 0,
        "oversize_splits": 0,
        "cuts_dropped_too_short": [],
        "anchors_inferred": 0,       # 模型漏了 [MASK]，切点位置是推断的
        "anchors_verbatim": 0,       # 模型按格式给的

        "echo_detected": False,
        "echo_ratio": 0.0,
        "echo_longest_verbatim": 0,
        "echo_anchors_discarded": 0,
        "atomic_snapped": 0,          # 落进表格内部、被推回单元边缘的切点
        "atomic_dropped": [],         # 推不动而被丢弃的切点（带原因）
        "degenerate_retry": False,
        "degenerate_retry_adopted": False,
        "failure_reason": "",
        "k_clamped": False,
        "k_clamp_merges": 0,
        "k_ceiling_violated": False,
        "clamp_ratio": 0.0,
        "candidate_invalid": False,
    }

    cuts: list[int] = []
    outlines: list[str] = []

    if not use_guided:
        prompt = build_full_prompt(doc.content_md, max_tokens=limit)
        raw, cost = _chat(llm, prompt, config)
        telemetry["llm_calls"] += 1
        telemetry["prompt_tokens"] += cost.get("prompt_tokens", 0)
        telemetry["completion_tokens"] += cost.get("completion_tokens", 0)
        parsed = parse_model_output(raw)
        telemetry["outline_source"] = parsed.outline_source

        # ---- 退化检测：模型把原文抄了一遍（不是"没锚点"这种格式问题）----
        echo = detect_verbatim_echo(raw, doc.content_md)
        telemetry["echo_detected"] = echo["is_echo"]
        telemetry["echo_ratio"] = echo["ratio"]
        telemetry["echo_longest_verbatim"] = echo["longest_verbatim"]
        if echo["is_echo"]:
            # **抄原文时必须作废它的锚点**。实测整篇原文装进一个 <chunk> 时，
            # 推断路径会在"块内标题"处猜出一个切点，而那个切点在原文里当然能找到
            # —— 于是一次纯抄写被解析成一个看起来完全正常的 2 块划分。
            # 这是最危险的一类假成功：指标全绿，实际模型什么都没做。
            telemetry["echo_anchors_discarded"] = len(parsed.anchors)
            parsed.anchors = []
        need_retry = echo["is_echo"] or not parsed.anchors
        if need_retry:
            # 同提示词重问没用（温度 0.1 近乎确定性），必须点名上一版的错误
            raw2, cost2 = _chat(llm, build_strict_prompt(
                doc.content_md, max_tokens=limit,
                k_ceiling=cap if len(parsed.anchors) > cap else None,
                echo_ratio=echo["ratio"]), config)
            telemetry["llm_calls"] += 1
            telemetry["prompt_tokens"] += cost2.get("prompt_tokens", 0)
            telemetry["completion_tokens"] += cost2.get("completion_tokens", 0)
            telemetry["degenerate_retry"] = True
            parsed_retry = parse_model_output(raw2)
            echo_retry = detect_verbatim_echo(raw2, doc.content_md)
            # 只有确实变好才采纳：重问也可能更糟（更长的抄写、更少的锚点）
            if parsed_retry.anchors and not echo_retry["is_echo"]:
                parsed = parsed_retry
                raw = raw2
                telemetry["degenerate_retry_adopted"] = True
                telemetry["echo_detected"] = False
                telemetry["echo_ratio"] = echo_retry["ratio"]
                telemetry["echo_longest_verbatim"] = echo_retry["longest_verbatim"]
                telemetry["outline_source"] = parsed_retry.outline_source
                telemetry["parse_problems"] = list(parsed_retry.problems)

        # 超界：先带着上界重问一次，再退化成机械合并。
        # 理由很实际 —— 机械合并"最短相邻对"不认语义，节点一多会把整章糊在一起。
        # 上界是公开的硬约束，把"不得超过 N 处"告诉模型不算收走它的自由度。
        if len(parsed.anchors) > cap:
            raw2, cost2 = _chat(llm, build_full_prompt(
                doc.content_md, max_tokens=limit, k_ceiling=cap), config)
            telemetry["llm_calls"] += 1
            telemetry["prompt_tokens"] += cost2.get("prompt_tokens", 0)
            telemetry["completion_tokens"] += cost2.get("completion_tokens", 0)
            parsed2 = parse_model_output(raw2)
            telemetry["repair_retry"] = True
            telemetry["k_raw_first"] = len(parsed.anchors)
            # 只用它当切点确实变少的时候：重问也可能更糟
            if parsed2.anchors and len(parsed2.anchors) < len(parsed.anchors):
                parsed = parsed2
                raw = raw2
                telemetry["repair_adopted"] = True
                telemetry["outline_source"] = parsed2.outline_source
            else:
                telemetry["repair_adopted"] = False
        telemetry["outline_chars"] = len(parsed.outline)
        telemetry["parse_problems"] = parsed.problems
        outlines.append(parsed.outline)
        cuts, level_counts, unresolved = _resolve_all(
            doc.content_md, parsed.anchors, telemetry)
        telemetry["anchors_total"] += len(parsed.anchors)
        telemetry["anchors_inferred"] += sum(1 for a in parsed.anchors if a.inferred)
        telemetry["anchors_verbatim"] += sum(1 for a in parsed.anchors
                                             if not a.inferred)
        telemetry["anchors_aligned"] += len(cuts)
        telemetry["align_levels"] = level_counts
        telemetry["unresolved"] = unresolved
        snapshot_raw = {"form": "full", "raw_response": raw,
                        "question_outline_internal_only": parsed.outline}
    else:
        outline = build_doc_outline(units)
        telemetry["outline_chars"] = len(outline)
        telemetry["outline_source"] = "doc_outline"   # 外化大纲：确定性生成、必须落盘
        telemetry["outline_externalized"] = True
        telemetry["doc_outline_persisted"] = bool(outline)
        seg_budget = min(config.llm_c2max_tokens, 12_000)
        spans = segment_by_tokens(units, budget=seg_budget)
        raws: list[str] = []
        level_all: dict[str, int] = {}
        all_unresolved: list[dict[str, Any]] = []
        seg_outlines: list[str] = []
        for idx, (s, e) in enumerate(spans, start=1):
            seg_text = doc.content_md[s:e]
            if not seg_text.strip():
                continue
            prompt = build_segment_prompt(seg_text, outline=outline, seg_index=idx,
                                          seg_total=len(spans), max_tokens=limit)
            raw, cost = _chat(llm, prompt, config)
            telemetry["llm_calls"] += 1
            telemetry["prompt_tokens"] += cost.get("prompt_tokens", 0)
            telemetry["completion_tokens"] += cost.get("completion_tokens", 0)
            raws.append(raw)
            parsed = parse_model_output(raw)
            telemetry["parse_problems"].extend(parsed.problems)
            seg_outlines.append(parsed.outline)
            # 只能在本段内部切：越界的锚点直接丢弃
            local_cuts, lv, unres = _resolve_all(
                seg_text, parsed.anchors, telemetry, offset=s)
            for k, v in lv.items():
                level_all[k] = level_all.get(k, 0) + v
            all_unresolved.extend(unres)
            telemetry["anchors_total"] += len(parsed.anchors)
            telemetry["anchors_inferred"] += sum(1 for a in parsed.anchors
                                                 if a.inferred)
            telemetry["anchors_verbatim"] += sum(1 for a in parsed.anchors
                                                 if not a.inferred)
            telemetry["anchors_aligned"] += len(local_cuts)
            cuts.extend(c for c in local_cuts if s < c < e)
        telemetry["align_levels"] = level_all
        telemetry["unresolved"] = all_unresolved
        outlines.extend(seg_outlines)
        snapshot_raw = {"form": "outline_guided", "doc_outline": outline,
                        "segment_count": len(spans), "raw_responses": raws,
                        "segment_outlines_internal_only": seg_outlines}

    if not cuts:
        # 失败原因必须分层：是**模型没做事**（抄原文 / 没给锚点）还是**格式没解析**
        # 还是**锚点在原文里找不到**。混成一个 "no_anchor_resolved" 会把人引去查解析器。
        if telemetry["echo_detected"]:
            reason = "verbatim_echo_of_source"
        elif telemetry["anchors_total"] == 0:
            reason = "no_anchors_in_output"
        else:
            reason = "anchors_unresolved"
        telemetry["failure_reason"] = reason
        telemetry["echo_detected"] = telemetry["echo_detected"]
        return {"partition": None, "telemetry": telemetry,
                "raw": snapshot_raw, "reason": reason}

    # 原子单元保护必须在构块之前：切进表格的行级位置推回表格边缘
    cuts, atom_info = guard_atomic_units(doc, cuts, units)
    telemetry["atomic_snapped"] = atom_info["snapped"]
    telemetry["atomic_dropped"] = atom_info["dropped"]
    if atom_info["detail"]:
        telemetry["atomic_snap_detail"] = atom_info["detail"][:20]

    telemetry["k_ceiling_violated"] = len(cuts) + 1 > cap
    # 顺序：先按锚点边界建块（不拆超长）-> 再按 K_cap 合并 -> 最后才拆超长。
    # 把超长拆分放进 K 统计里就会把「模型切了几刀」和「尺寸兜底多切了几刀」
    # 混成一个数（实测把 1 个锚点边界报成 K=4）。
    part0 = partition_from_cuts(doc, cuts, candidate="c2_model_split",
                                token_limit=limit, unit_table=units,
                                snap_to_units=False, oversize_split=False,
                                meta={"c2_form": telemetry["c2_form"],
                                      "anchors_aligned": telemetry["anchors_aligned"],
                                      "anchor_only": True})
    telemetry["k_raw"] = part0.k
    telemetry["cuts_dropped_too_short"] = part0.meta.get("cuts_dropped_too_short") or []
    # 收口层的修复动作也要出现在 telemetry 里：`cuts_dropped_too_short: []` 单独看
    # 会让人以为"模型这次切得很规矩"，实际常常是**先被挪到单元边界**了。
    telemetry["cuts_repaired_inside_unit"] = part0.meta.get("cuts_repaired_inside_unit") or []
    telemetry["cuts_unstuck_heading_only"] = part0.meta.get("cuts_unstuck_heading_only") or []
    telemetry["cuts_list_guard"] = part0.meta.get("cuts_list_guard") or []
    telemetry["cuts_dropped_edges"] = part0.meta.get("cuts_dropped_edges") or []
    telemetry["cuts_dropped_blank"] = part0.meta.get("cuts_dropped_blank") or []
    part, clamp_info = clamp_k(part0, k_cap=cap)
    telemetry["k_final"] = clamp_info["k_after"]
    telemetry["k_clamped"] = clamp_info["clamped"]
    telemetry["k_clamp_merges"] = clamp_info["merges"]
    telemetry["clamp_ratio"] = round(clamp_info["k_before"] / max(cap, 1), 3)
    # 合并会破坏"切点来自模型锚点"这点，所以在表示层如实标注
    if clamp_info["clamped"]:
        part.meta["anchor_only"] = False
        part.meta["representation_note"] = (
            "K 触顶后做过机械合并，部分边界不再来自模型锚点")
    # **章节播种**：模型切点 ∪ 章节边界，放在 K 封顶之后。
    # 顺序必须是这个：K_cap 说的是"模型可以切几刀"，播种是结构事实，不是模型判断。
    # 若在建块前就并进去，K_cap 会去机械合并它 —— 而合并恰恰会把章节边界糊掉，
    # 等于自己拆自己（实测 k_raw 从 2 涨到 5，clamp 又把 5 并回 2）。
    #
    # 为什么需要播种：模型会跳过真实章节边界。实测这份 .doc，它把
    # `# 一、适用团队` 与 `# 二、客户要求提前结清处理流程` 当成同一章节的一部分
    # （prompt 也明确要求"不要在每个小标题处都切一刀"），于是两块糊在一起 -> 跨节。
    section_units, sec_level, levels_present = section_heading_units(
        doc, units=units, level_max=section_level_max)
    telemetry["section_level_max"] = sec_level
    telemetry["heading_levels_present"] = levels_present
    seeded: list[int] = []
    if seed_section_cuts:
        seeded = sorted({deco_start(u) for u in section_units
                         if 0 < deco_start(u) < doc.char_count})
        telemetry["seeded_section_cuts"] = seeded
        cuts_from_model = sorted({c.start for c in part.chunks[1:]})
        telemetry["cuts_after_clamp"] = cuts_from_model
        merged_cuts = sorted(set(cuts_from_model) | set(seeded))
        if merged_cuts != cuts_from_model:
            part_seeded = partition_from_cuts(
                doc, merged_cuts, candidate="c2_model_split", token_limit=limit,
                unit_table=units, snap_to_units=False, oversize_split=False,
                keep_cuts=set(seeded),
                representation=part.representation,
                meta={**part.meta, "seed_section_cuts": True,
                      "seeded_cuts": seeded})
            telemetry["k_with_seeded"] = part_seeded.k
            telemetry["cuts_from_seed"] = [c for c in merged_cuts
                                           if c not in set(cuts_from_model)]
            part = part_seeded

    # 最后才做尺寸兜底拆分：它不改变 K 的语义，单独计数
    part, oversize = split_oversize_partition(doc, part, token_limit=limit)
    telemetry["oversize_splits"] = oversize
    telemetry["k_with_oversize_split"] = part.k
    if oversize:
        part.meta["representation_note"] = (
            (part.meta.get("representation_note") or "")
            + f"；另有 {oversize} 处因超长被强制拆分，其边界不来自模型锚点")
    return {"partition": part, "telemetry": telemetry,
            "raw": snapshot_raw, "reason": ""}


# 合法输出的体量：一个切点一行 ≈ 25 token；K_cap 一般十几到二十几。
# 早期用 4096 是错的 —— 它给了模型"抄完整篇"的预算，实测第一次就抄了 6203 字。
# 把上限压到合法答案的量级，让"抄原文"在结构上就不成立（抄到一半就断了，
# 截断的抄写不会被误当成有效切分）。
_C2_MAX_COMPLETION = 1024


def _chat(llm: Any, prompt: str, config: Any,
          *, max_completion: int | None = None) -> tuple[str, dict[str, int]]:
    from ..core.types import Cost

    try:
        result = llm.chat(prompt, max_tokens=min(
            config.llm_c2max_tokens,
            max_completion or _C2_MAX_COMPLETION), temperature=0.1)
    except Exception as exc:                          # noqa: BLE001
        raise fail(code=ToolErrorCode.MODEL_ERROR,
                   message=f"c2 model call failed: {exc}", retryable=True) from exc
    cost = getattr(result, "cost", None)
    return (getattr(result, "text", "") or "", {
        "prompt_tokens": getattr(cost, "prompt_tokens", 0) if cost else 0,
        "completion_tokens": getattr(cost, "completion_tokens", 0) if cost else 0,
    })


def _resolve_all(segment: str, anchors: Sequence[SplitAnchor],
                 telemetry: dict[str, Any], *, offset: int = 0
                 ) -> tuple[list[int], dict[str, int], list[dict[str, Any]]]:
    """逐个锚点定位，并**强制单调整**。

    QChunker 原实现没有单调性检查（`re.findall(...)[0]`），于是模型顺序一乱就会
    静默产出交叉/重叠的块。这里每个锚点都必须严格大于上一切点，否则记为
    `unresolved` 并带原因 —— 宁可少一个切点，也不要一个顺序错误的切点。
    """
    counts: dict[str, int] = {}
    cuts: list[int] = []
    unresolved: list[dict[str, Any]] = []
    for idx, anchor in enumerate(anchors, start=1):
        expected_min = (cuts[-1] + MIN_ANCHOR_CHARS) if cuts else MIN_ANCHOR_CHARS
        al = align_anchor(segment, anchor, expected_min=expected_min,
                          expected_pos=cuts[-1] if cuts else None)
        counts[al.level] = counts.get(al.level, 0) + 1
        if not al.ok:
            if len(unresolved) < MAX_MATCH_REPORTS:
                unresolved.append({"index": idx, "level": al.level,
                                   "note": al.note,
                                   "head": anchor.head[:24],
                                   "tail": anchor.tail[:24]})
            continue
        pos = int(al.pos) + offset
        if cuts and pos <= cuts[-1]:
            if len(unresolved) < MAX_MATCH_REPORTS:
                unresolved.append({"index": idx, "level": al.level,
                                   "note": "non-monotonic vs previous cut",
                                   "pos": pos, "prev": cuts[-1]})
            continue
        cuts.append(pos)
    return cuts, counts, unresolved
