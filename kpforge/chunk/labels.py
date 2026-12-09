"""Chunking-station 标注工具 A：LLM 成对偏好判官。

**这是一个标签源，不是评分器。** 它独立于 `chunk_score` 工作：只看两个切分
方案的实际文本，判断哪一个在"知识原子性/完整性"上更好。它存在的理由：

我们没有办法评价一个切分的**绝对好坏**（不知道满分是多少），所以 ChunkScore
只能当作"偏好序"用。那么它到底准不准？唯一的办法是拿另一个独立的偏好序来
比 —— 拿不到外部标签，就只能让模型来当这个标签源。这个工具就是那个标签源，
它必须能用、能单跑、能被别的脚本调用，并且**与打分逻辑完全解耦**：

  - 不读 ChunkScore，不看 BQ/SS/SD，不看 K（K 只用于展示，不进判断依据）
  - 判的是文本本身：块内是不是同一件事、块与块之间有没有被切断的知识单元
  - 成对判断，C(n,2) 次调用；每次调换顺序再判一次（A/B 位置偏置必须测）

输出是"胜/负/平"的成对标签 + 由标签导出的排序，而不是分数。这样它与
ChunkScore 的序数校验（Kendall τ）才有意义：两个序数之间比，不用标定。
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from ..core.tool import ToolRegistry, tool
from ..core.types import (
    Cost, CostClass, ToolErrorCode, ToolFailure, ToolResult,
)
from ..parse.base import ParsedDocument
from .structural import Partition

_JUDGE_SYSTEM = """你在评估中文文档的**分块**质量。分块是为了后续知识抽取：
每一块会被单独送去做知识抽取，抽出"原子知识单元"（一条规则、一个流程、一个条件）。

判断唯一考虑两件事：
1. **原子性**：块内不该混入两个不同的知识主题（比如一条讲"适用范围"、一条讲"处罚"）。
2. **完整性**：一个知识单元不该被切到两块里（比如"条件"在块A末尾、"结果"在块B开头）。

不要考虑块的数量多少、块的长短、格式是否整齐、排版是否好看。
块数多不等于好，块数少也不等于好。

只输出一行 JSON：{"winner": "A"|"B"|"tie", "reason": "不超过40字的理由"}
"""

_JUDGE_USER = """下面是对**同一篇文档**的两种分块方案。每块开头标了序号与字数。

### 方案 A（{ka} 块）
{a}

### 方案 B（{kb} 块）
{b}

哪个方案在"知识原子性与完整性"上更好？只输出那一行 JSON。
"""


def _excerpt(part: Partition, max_chars: int) -> str:
    """把候选压成判官能读的摘要：每块取头尾各若干字，保留块的起止语境。

    不整块投喂有两个理由：一是长度（一块 2000 token，两方案各十来块会爆，
    而判断"块首是否接续前块、块内是否换题"只需要边界附近的文本）；
    二是**截断位置本身就是判据的一部分**：头尾都看得见，才能看出知识单元
    是否被切断在两块之间。
    """
    out = []
    for i, c in enumerate(part.chunks, start=1):
        text = c.text.strip()
        if len(text) <= max_chars:
            out.append(f"[{i}] ({len(text)}字) {text}")
            continue
        head = max_chars // 2
        tail = max_chars - head
        out.append(f"[{i}] ({len(text)}字) {text[:head]} …… {text[-tail:]}")
    return "\n\n".join(out)


def _parse_verdict(raw: str) -> tuple[str | None, str]:
    """从模型输出里取 winner/reason。畸形输出必须如实报错，不能猜。"""
    text = (raw or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, f"no JSON object in judge output: {text[:80]!r}"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return None, f"bad JSON: {exc}"
    win = str(obj.get("winner", "")).strip().lower()
    if win not in ("a", "b", "tie"):
        return None, f"winner must be A/B/tie, got {obj.get('winner')!r}"
    return ("A" if win == "a" else "B" if win == "b" else "tie",
            str(obj.get("reason", ""))[:120])


@tool(
    name="chunk_preference_judge",
    cost=CostClass.EXPENSIVE_LLM,
    description=(
        "**标签源（与打分解耦）**：让 LLM 成对比较同一文档的多种切分方案，"
        "判断哪个在知识原子性/完整性上更好，输出胜/负/平的成对标签与导出排序。"
        "不读 ChunkScore、不看 BQ/SS/SD；每对调用两次（正反各一次）以测量位置偏置。"
    ),
    params={"type": "object", "properties": {
        "partitions": {"type": "array", "items": {"type": "object"},
                       "description": ">=2 个 partition（同一文档的不同切分）"},
        "excerpt_chars": {"type": "integer", "default": 200,
                          "description": "每块投喂给判官的字数上限（头尾各一半）"},
        "max_pairs": {"type": "integer", "default": 10,
                      "description": "最多判多少对（C(n,2) 可能很贵，超出则截断并标注）"},
        "document": {"type": "object",
                     "description": "四件套（可选）；给得出才做结构完整性旁证"},
    }, "required": ["partitions"]},
    returns=("pairwise[{a,b,vote_ab,vote_ba,consistent,winner,reason}] + "
             "ranking + position_bias + degraded"),
    tags=["chunk", "label", "judge", "preference"],
    deterministic=False,
    idempotent=False,
    timeout_s=600.0,
)
def _chunk_preference_judge(ctx: "RunContext", partitions: list[dict],
                            excerpt_chars: int = 200,
                            max_pairs: int = 10,
                            document: dict | None = None) -> ToolResult:
    from ..chunk.structural import partition_integrity

    parts: list[Partition] = [Partition.from_dict(p) for p in partitions]
    if len(parts) < 2:
        return ToolResult(ok=False, tool="chunk_preference_judge", error=ToolFailure(
            code=ToolErrorCode.INVALID_ARGS,
            message="need >= 2 partitions to compare").error)

    pairs = list(combinations(parts, 2))
    truncated = len(pairs) > max_pairs
    pairs = pairs[:max_pairs]

    llm = getattr(ctx, "llm", None)
    if llm is None or not hasattr(llm, "chat"):
        return ToolResult(ok=False, tool="chunk_preference_judge", error=ToolFailure(
            code=ToolErrorCode.MODEL_ERROR,
            message="no LLM client: this tool is a model-based label source").error)

    meter = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    lock = threading.Lock()
    cost = Cost()

    def ask(a: Partition, b: Partition) -> tuple[str | None, str, str]:
        """判一次：返回 (winner_in_A_B_terms, reason, why)。A 是第一个参数。"""
        prompt = _JUDGE_USER.format(
            ka=len(a.chunks), kb=len(b.chunks),
            a=_excerpt(a, excerpt_chars), b=_excerpt(b, excerpt_chars))
        try:
            got = llm.chat(prompt, system=_JUDGE_SYSTEM, max_tokens=120)
        except Exception as exc:                      # noqa: BLE001
            return None, "", f"{type(exc).__name__}: {exc}"
        with lock:
            meter["calls"] += 1
            c = getattr(got, "cost", None)
            if c is not None:
                meter["prompt_tokens"] += getattr(c, "prompt_tokens", 0)
                meter["completion_tokens"] += getattr(c, "completion_tokens", 0)
        win, note = _parse_verdict(getattr(got, "text", ""))
        return win, note, ""

    workers = max(1, int(getattr(ctx.config, "text_capacity", 1) or 1))

    def judge_pair(pair):
        a, b = pair
        # 正序：A=a, B=b。反序：A=b, B=a。两个方向都判，才能识别位置偏置。
        w1, r1, why1 = ask(a, b)
        w2, r2, why2 = ask(b, a)
        if w1 is None or w2 is None:
            return {"a": a.candidate, "b": b.candidate, "winner": None,
                    "consistent": False,
                    "note": why1 or why2 or "judge failed"}
        # 统一到 "a vs b" 视角：反序里 A 是 b，所以 A 胜 = b 胜
        v1 = "a" if w1 == "A" else "b" if w1 == "B" else "tie"
        v2 = "b" if w2 == "A" else "a" if w2 == "B" else "tie"
        return {"a": a.candidate, "b": b.candidate,
                "ka": len(a.chunks), "kb": len(b.chunks),
                "vote_ab": v1, "vote_ba": v2,
                "consistent": v1 == v2,
                "winner": v1 if v1 == v2 else "tie",
                "reason_ab": r1, "reason_ba": r2}

    if workers > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(judge_pair, pairs))
    else:
        rows = [judge_pair(pr) for pr in pairs]

    # 由成对标签导出的排序：胜场数（平局不计），同分按候选名稳定排序
    wins = {p.candidate: 0.0 for p in parts}
    votes = {p.candidate: 0 for p in parts}
    for row in rows:
        if row["winner"] in ("a", "b"):
            # 这里曾经写成 wins[row["winner"]]，而 row["winner"] 是 "a"/"b" 这两个
            # **字面量**，候选名其实在 row["a"]/row["b"] 里 —— 于是 KeyError('a')。
            wins[row[row["winner"]]] += 1.0
        elif row["winner"] == "tie":
            wins[row["a"]] += 0.5
            wins[row["b"]] += 0.5
        if row["winner"] is not None:
            votes[row["a"]] += 1
            votes[row["b"]] += 1
    ranking = sorted(wins, key=lambda c: (-wins[c], c))

    inconsistent = sum(1 for r in rows if r["winner"] is not None and not r["consistent"])
    failed = sum(1 for r in rows if r["winner"] is None)

    # 旁证（可选）：判官眼里的"更好"与结构上"是否跨节"是否同向。
    # 拿不到文档就不做这个核对 —— 绝不编一个假文档进去让它算出一堆 0。
    integrity: dict[str, dict] = {}
    if document is not None:
        try:
            from ..parse.base import ParsedDocument
            doc_obj = ParsedDocument.from_delivery(document)
        except Exception:                             # noqa: BLE001
            doc_obj = None
        if doc_obj is not None:
            for p in parts:
                integ = partition_integrity(doc_obj, p)
                integrity[p.candidate] = {
                    "section_purity": integ.get("section_purity"),
                    "defect_rate": integ.get("defect_rate")}

    degraded: list[str] = []
    if failed:
        degraded.append(f"{failed}/{len(rows)} pairs: judge produced no usable verdict")
    if inconsistent:
        degraded.append(f"{inconsistent}/{len(rows)} pairs flipped when A/B swapped "
                        f"(position bias)")
    if truncated:
        degraded.append(f"only {max_pairs} pairs judged (max_pairs)")
    if not integrity:
        degraded.append("integrity cross-check skipped: no readable document")

    return ToolResult(ok=True, tool="chunk_preference_judge", data={
        "pairs": rows, "ranking": ranking, "wins": {k: round(v, 3) for k, v in wins.items()},
        "votes": votes, "integrity_by_candidate": integrity,
        "position_bias": {"inconsistent": inconsistent, "of": len(rows)},
        "degraded": degraded,
        "cost": {"calls": meter["calls"],
                 "prompt_tokens": meter["prompt_tokens"],
                 "completion_tokens": meter["completion_tokens"]},
        "k_seen": {p.candidate: len(p.chunks) for p in parts},
        "note": ("标签源，与 ChunkScore 完全解耦；只看文本本身。"
                 "K 只作展示，不作为判断依据。"),
    }, cost=Cost(prompt_tokens=meter["prompt_tokens"],
                 completion_tokens=meter["completion_tokens"],
                 calls=meter["calls"]))


def register(registry: ToolRegistry) -> None:
    registry.register(_chunk_preference_judge())
    registry.register(_chunk_label_agreement())


@tool(
    name="chunk_label_agreement",
    description=(
        "三方序数一致性校验：把 ChunkScore 的排序，与**两个独立标签源**"
        "（判官 chunk_preference_judge、下游探针 chunk_downstream_quality）的排序对比，"
        "输出 Kendall τ。**不做标定、不设绝对阈值**——只问'三个序数是否一致'。"
    ),
    params={"type": "object", "properties": {
        "chunkscore_ranking": {"type": "array", "items": {"type": "string"},
                               "description": "ChunkScore 从好到差的候选名"},
        "judge_ranking": {"type": "array", "items": {"type": "string",
                                                     "description": "判官导出的排序"}},
        "probe_ranking": {"type": "array", "items": {"type": "string",
                                                     "description": "下游探针导出的排序"}},
        "by": {"type": "string", "default": "probe", "enum": ["judge", "probe"],
               "description": ("主判据用哪个标签源。默认 probe：它量的是**可核对的事实**"
                               "（抽空/重复/主题/span），judge 量的是模型意见，"
                               "实测 10 对里有 7 对在 A/B 互换后翻盘")},
    }, "required": ["chunkscore_ranking", "judge_ranking"]},
    returns="tau[chunkscore_vs_judge, chunkscore_vs_probe, judge_vs_probe] + verdict",
    tags=["chunk", "label", "agreement"],
    deterministic=True,
    idempotent=True,
)
def _chunk_label_agreement(ctx: "RunContext", chunkscore_ranking: list[str],
                           judge_ranking: list[str],
                           probe_ranking: list[str] | None = None,
                           by: str = "probe") -> ToolResult:
    from ..chunk.score import kendall_tau

    def tau_of(r1: list[str], r2: list[str]) -> tuple[float | None, str]:
        common = [c for c in r1 if c in r2]
        if len(common) < 2:
            return None, f"only {len(common)} candidates in common"
        # 把名次当数值，直接送进 kendall_tau —— 两条序数的秩相关
        ranks1 = {c: float(i) for i, c in enumerate(r1)}
        ranks2 = {c: float(i) for i, c in enumerate(r2)}
        v = kendall_tau([(ranks1[c], ranks2[c]) for c in common])
        return v, ""

    t_j, why_j = tau_of(chunkscore_ranking, judge_ranking)
    t_p, why_p = (tau_of(chunkscore_ranking, probe_ranking)
                  if probe_ranking else (None, "no probe ranking"))
    t_jp, why_jp = (tau_of(judge_ranking, probe_ranking)
                    if probe_ranking else (None, "no probe ranking"))

    verdict, reason = "mixed", ""
    main_tau = t_j if by == "judge" else t_p
    if main_tau is None:
        verdict = "inconclusive"
        reason = why_j if by == "judge" else why_p
    elif main_tau >= 0.5:
        verdict = "agree"
        reason = f"τ={main_tau} vs {by}"
    elif main_tau <= -0.5:
        verdict = "disagree"
        reason = (f"τ={main_tau}: ChunkScore ranks candidates the OPPOSITE way from {by}. "
                  f"当主判据说反了时，分数不可用于择优")
    else:
        verdict = "mixed"
        reason = f"τ={main_tau} vs {by}: no clear order agreement"

    return ToolResult(ok=True, tool="chunk_label_agreement", data={
        "tau": {"chunkscore_vs_judge": t_j, "chunkscore_vs_probe": t_p,
                "judge_vs_probe": t_jp},
        "primary": by, "verdict": verdict, "reason": reason,
        "rankings": {"chunkscore": chunkscore_ranking, "judge": judge_ranking,
                     "probe": probe_ranking},
        "n": len([c for c in chunkscore_ranking if c in judge_ranking]),
        "note": ("序数一致性，不做标定。两个标签源若互不一致（judge_vs_probe τ 低），"
                 "那是标签源本身的问题，不能拿它判分数。"),
    })