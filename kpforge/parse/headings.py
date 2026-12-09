"""编号链标题识别：把 `1、` / `2、` 这一层从"白名单正则"升级成**链级投票**。

## 为什么不能看单行

同一份真实文档里，同样写成 `1、` 的段落有两类，语义完全相反：

    1、停催停拨释放条件          （8 字，不以句读结尾）        -> 子标题
    2、处理方式                  （4 字）                      -> 子标题
    3、停催停拨释放模板          （8 字）                      -> 子标题

    1、特殊队列判断方式：通过…（66 字，以 。：结尾）           -> 列表项
    …
    9、如客户要求解绑联系人…（34 字）                          -> 列表项

更狠的例子：`4、特殊产品按要求执行` 只有 9 个字、也不带句读，**单行看就是个标题**，
但它同一条链的前三条都是 167/141 字的长句 —— 整链是列表。所以判据必须落在**整条链**上：
一条链要么整条是标题层，要么整条是列表，中间不许"混着判"。

## 判据（链级投票）

链 = 同编号族、编号从 1 起连续递增的一段段落。判为标题层当且仅当：

1. 链内**每一条**正文 ≤ `max_chars`（默认 20 字）—— 标题短，列表项长；
2. 链内**每一条**都不以句读/冒号/右括号结尾 —— 标题不带句号；
3. 链长 ≥ `min_chain`（默认 2）—— 孤零零一条 `1、` 不做判断（证据不足）。

任一条不满足 → 整链判为正文列表。这个阈值是在真实语料上数出来的（见上），
**必须在 golden 集（≥30 篇）上复核**；置信度按来源给（见 `HEADING_CONFIDENCE`），
下游按置信度决定信不信，而不是把 0.6 的推断当成事实。

## 层级

`1、` 这层只可能是**二级**（一级是 `一、`）：`level=2`。这条不是形式主义——
`structural.section_heading_units()` 取"最浅那层"当"节"，所以 `N、` 的误判
永远影响不到章节播种与 G3 的跨节判定，只影响 c1/c3 的单元与孤儿守卫。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

# `1、` / `1．`。不带 `.`（半角点）—— 那在数字里是小数点，在文本文件里几乎都是
# 版式残留，误判代价远大于收益。
ARABIC_ITEM = re.compile(r"^([0-9]{1,2})[、．]")
# `一、` 中文族（A2）：只在样式标题不可用时才启用，判据与阿拉伯族完全相同。
CN_ITEM = re.compile(r"^([一二三四五六七八九十]+)\s*[、．]")
_CN_DIGIT = {ch: i for i, ch in enumerate("一二三四五六七八九", start=1)}

# 族 → 层级。`一、` 是一级（节），`1、` 只可能是二级（见模块 docstring）。
FAMILY_LEVEL = {"cn": 1, "arabic": 2}

# 标题不带句读：句号/分号/逗号/冒号/右括号结尾的都是句子（或带"（2025xxxx更）"尾注）
HEADING_TAIL = ("。", "；", ";", "，", ",", "：", ")", "）")

# 目录行：`1、总则\t3`。数字目录看起来完全像标题链（短、无句读），
# 唯一的区别是尾巴上挂了个页码 —— 整链只要有这一条，就按目录处理。
PAGE_TAIL = re.compile(r"(\t|\s{2,})\s*[0-9]{1,4}\s*$")

HEADING_CONFIDENCE = {
    "style": 0.95,            # Word 样式/outlineLvl：权威
    "cn_numbering": 0.90,     # `一、` 这层：实测几乎零误判
    "arabic_chain": 0.60,     # 链级投票：可用，但必须承认是启发式
    "font_rank": 0.80,        # PDF 字号排名
    "markdown": 0.95,         # `#` 自带层级，不用猜
}


@dataclass
class NumberedChain:
    """一条编号链（含判定结果，落盘可复核）。"""

    family: str
    numbers: list[int]
    indices: list[int]
    bodies: list[str]
    verdict: str = "list"           # "heading" | "list"
    reason: str = ""
    defects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family, "numbers": self.numbers,
            "indices": self.indices, "lengths": [len(b) for b in self.bodies],
            "verdict": self.verdict, "reason": self.reason,
            "defects": self.defects,
        }


def _cn_to_int(label: str) -> int | None:
    """`一`..`九` / `十` / `十一`..`十九` / `二十` → int。够用即可，不做大数。"""
    if not label:
        return None
    if label == "十":
        return 10
    if len(label) == 1:
        return _CN_DIGIT.get(label)
    if label.startswith("十"):
        rest = _CN_DIGIT.get(label[1:])
        return 10 + rest if rest else None
    if len(label) == 2 and label[0] in _CN_DIGIT and label[1] == "十":
        return _CN_DIGIT[label[0]] * 10
    return None


def classify_numbered_chains(
    texts: Sequence[str], *, max_chars: int = 20, min_chain: int = 2,
    families: Sequence[str] = ("arabic",),
) -> tuple[dict[int, int], list[NumberedChain]]:
    """返回 `({段落下标: 层级}, 每条链的判定)`。

    只接受**候选**段落（调用方已经排除样式标题），下标即调用方列表下标。

    `families` 默认只认 `1、`（阿拉伯族）。传 `("arabic", "cn")` 时也认 `一、`/`二、`
    中文族（层级 1）—— 这是 A2，只在"整篇没有可用样式标题"的兜底路径里启用。
    两种族的判据**完全同一套**（链内每项 ≤ max_chars、无句读尾、链长 ≥ min_chain），
    所以打开它只扩大覆盖面，不放松标准。
    """
    items: list[tuple[int, int, str, str]] = []      # (idx, num, family, body)
    for idx, raw in enumerate(texts):
        first = (raw or "").splitlines()[0].strip()
        m_ar = ARABIC_ITEM.match(first) if "arabic" in families else None
        m_cn = CN_ITEM.match(first) if "cn" in families else None
        if m_ar:
            num, family, end = int(m_ar.group(1)), "arabic", m_ar.end()
        elif m_cn:
            num = _cn_to_int(m_cn.group(1))
            if num is None:
                continue
            family, end = "cn", m_cn.end()
        else:
            continue
        body = first[end:].strip()
        items.append((idx, num, family, body))

    chains: list[list[tuple[int, int, str, str]]] = []
    # **按族分链**：`一、` 与 `1、` 是两层，阿拉伯条目夹在中间不该打断中文族的
    # 连续性（`二、`…`三、` 之间隔着 `1、`…`9、`，混在一条游标里会把 `四、`…`七、`
    # 各自切成"长度 1 的链"从而被判证据不足 —— 实测 7 个中文节只剩 2 个被认出来）。
    for fam in {i[2] for i in items}:
        cur: list[tuple[int, int, str, str]] = []
        for item in items:
            if item[2] != fam:
                continue
            if cur and item[1] == cur[-1][1] + 1:
                cur.append(item)
            else:
                if cur:
                    chains.append(cur)
                cur = [item]
        if cur:
            chains.append(cur)
    chains.sort(key=lambda c: c[0][0])

    approved: dict[int, int] = {}
    records: list[NumberedChain] = []
    for chain in chains:
        rec = NumberedChain(family=chain[0][2],
                            numbers=[c[1] for c in chain],
                            indices=[c[0] for c in chain],
                            bodies=[c[3] for c in chain])
        if len(chain) < min_chain:
            rec.verdict = "list"
            rec.reason = f"chain too short ({len(chain)} < {min_chain}): not enough evidence"
            records.append(rec)
            continue
        toc_like = [i for i, c in enumerate(chain) if PAGE_TAIL.search(c[3])]
        too_long = [i for i, c in enumerate(chain) if len(c[3]) > max_chars]
        bad_tail = [i for i, c in enumerate(chain)
                    if c[3] and c[3][-1] in HEADING_TAIL]
        if toc_like:
            rec.defects.append(f"toc_page_tail@{toc_like}")
        if too_long:
            rec.defects.append(f"too_long@{too_long}")
        if bad_tail:
            rec.defects.append(f"sentence_tail@{bad_tail}")
        if too_long or bad_tail or toc_like:
            rec.verdict = "list"
            rec.reason = "at least one item is sentence-like -> whole chain is a list"
        else:
            rec.verdict = "heading"
            rec.reason = (f"all {len(chain)} items <= {max_chars} chars, "
                          f"no sentence tail")
            level = FAMILY_LEVEL.get(chain[0][2], 2)
            for c in chain:
                approved[c[0]] = level
        records.append(rec)
    return approved, records