"""抽取站点的**确定性裁判层**：模型产出的知识点先过这里，才允许写库。

口径与 `knowledge_system` 严格一致（`atoms` 索引的固定结构 + v7 的 8 模态），
KPForge 只换流程，不换这些：

1. **模态**：`modality` 必须是 8 个业务模态之一；`content` 形态必须符合该模态模板
   （首行前缀/结构对不上 = 模态选错，拒收，交反思重判）。
2. **行号锚定**：`source_lines` 是 **chunk 内 1-based 闭区间**（KS `line_refs.py` 的约定），
   最多 3 段；越界按 KS 的 `clamped` 语义夹到边界并记质量，完全无效则拒收。
3. **空壳拦截**：`summary` 与 `content` 归一化后一字不差 = 空壳（v7 明确视为无效）。
4. **去重**：同一 chunk 内 content 归一化重复或近重复（shingle Jaccard ≥0.9）只留一条。
5. **防过度补充**：反思新增 ≤ 基线 × `max_kp_growth_ratio`（默认 0.5）。

这里没有任何模型调用：同输入永得同裁决 —— 这是"模型可以换、库里的东西仍然可验证"的唯一保证。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from typing import Any, Iterable

from .modalities import MODALITIES, check_content, is_modality

DEFAULT_MAX_GROWTH_RATIO = 0.5     # §5.5 护栏 4：反思新增 ≤ 首轮 × 0.5
NEAR_DUP_RATIO = 0.9              # 内容包含度阈值（见 containment_ratio）
MAX_SPANS = 3                      # 与 KS `line_refs.MAX_SPANS` 一致（引用形状上限）

_WS = re.compile(r"[ \t\u3000]+")
_BOOK_TITLE = re.compile(r"《[^》]{1,40}》")
# 去掉书名、标点与"引用类连接词"后还剩多少"实质内容"
_SHELL_FILLER = re.compile(r"[\s，,。、；;:：！!？?\-—（）()「」“”\"']|的|了|及|与|和"
                           r"|参考|依据|根据|详见|参见|参照|以|为准|执行")
SHELL_RESIDUAL_CHARS = 6
_SHINGLE = 7


# --------------------------------------------------------------------------- #
# 归一化 / 去重
# --------------------------------------------------------------------------- #
def normalize(text: Any) -> str:
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    return _WS.sub(" ", s).strip()


def content_sha(text: Any) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()[:16]


def _shingles(text: str, k: int = _SHINGLE) -> set[str]:
    s = normalize(text)
    if len(s) <= k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def containment_ratio(a: str, b: str) -> float:
    """**包含度**（不是 Jaccard）：交集 / 较短一方。

    为什么用包含度：去重要防的是"同一条事实被写成长短两版"（`停催是指…催收。` 与
    `停催是指…催收，坐席需按流程。`）。Jaccard 会把这种长短版判成"不相似"
    （分母被长的那条拉大），包含度才抓得住。代价是**短句会被判成重复** —— 这正确：
    短的那条不再提供新事实。
    """
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def near_duplicate(a: str, b: str, *, ratio: float = NEAR_DUP_RATIO) -> bool:
    return containment_ratio(a, b) >= ratio


# --------------------------------------------------------------------------- #
# 行号锚定（口径 = KS `line_refs.py`：chunk 内 1-based 闭区间）
# --------------------------------------------------------------------------- #
def count_lines(text: str) -> int:
    return len(str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))


def as_pairs(raw: Any) -> list[tuple[int, int]]:
    """容忍多种写法：`[[3,12]]` / `[3,12]` / `"3-12"` / `{"start":3,"end":12}`。"""
    if raw in (None, "", []):
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            nums = re.findall(r"\d+", raw)
            return [(int(nums[0]), int(nums[1]))] if len(nums) >= 2 else []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    pairs: list[tuple[int, int]] = []
    for it in raw:
        if isinstance(it, dict):
            s, e = it.get("start"), it.get("end")
            if s is not None and e is not None:
                pairs.append((int(s), int(e)))
        elif isinstance(it, (list, tuple)) and len(it) >= 2:
            pairs.append((int(it[0]), int(it[1])))
    return pairs


def build_line_spans(raw: Any, n_lines: int, chunk_id: str
                     ) -> tuple[list[dict[str, Any]], str, str]:
    """把模型的 `source_lines` 变成 ES 的 `source_line_spans`（KS 同结构）。

    **`max_spans` 是"引用形状"的约束，不是知识点质量**：KS v7 要求"最多 3 段、段内连续"，
    目的是防模型把整块按行拆成一堆碎片当证据。所以超 3 段时的处置是**合并最靠拢的两段**
    （反复合并"间隔最小"的相邻对，直到 ≤3 段），而不是丢掉整条、也不是粗暴保留前 3 段
    —— 前者是拿格式问题惩罚内容，后者会静默丢证据。合并只发生在相邻区间之间，
    合并后仍连续，所以 `source_line_spans` 的语义不变（仍是"依据在哪几行"）。

    返回 (spans, quality, reason)；quality ∈ {`model`, `clamped`, `fallback`}（KS 口径），
    reason 非空表示整条不可用（拒收）。
    """
    pairs = as_pairs(raw)
    if not pairs:
        return [], "fallback", "source_lines_missing"

    clamped = False
    norm: list[tuple[int, int]] = []
    for start, end in pairs:
        if end < start:
            start, end = end, start
        if start < 1:
            start, clamped = 1, True
        if end > n_lines:
            end, clamped = n_lines, True
        if start > n_lines or end < 1:
            return [], "fallback", "source_lines_out_of_range"
        norm.append((int(start), int(end)))
    norm.sort()

    merged: list[tuple[int, int]] = list(norm)
    while len(merged) > MAX_SPANS:
        # 找"间隔最小"的相邻对并合并：优先收拢本来就连着的证据，尽量不动离散的
        gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
        i = min(range(len(gaps)), key=lambda k: gaps[k])
        merged[i:i + 2] = [(merged[i][0], max(merged[i][1], merged[i + 1][1]))]
    spans = [{"chunk_id": chunk_id, "start": st, "end": en} for st, en in merged]
    return spans, ("clamped" if clamped else "model"), ""


def slice_lines(text: str, start: int, end: int) -> str:
    """按行号取原文（供 `read_range`/证据回看；与 spans 同一套 split 规则）。"""
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(lines[max(0, start - 1):end])


# --------------------------------------------------------------------------- #
# 批量裁决
# --------------------------------------------------------------------------- #
def validate_atoms(kps: Iterable[Any], chunk_text: str, *, chunk_id: str,
                   phase: str = "round1",
                   base_count: int = 0,
                   max_growth_ratio: float = DEFAULT_MAX_GROWTH_RATIO,
                   near_dup_ratio: float = NEAR_DUP_RATIO,
                   ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """返回 (通过的知识点, 被拒记录)。通过项已带 `modality`/`summary`/`source_line_spans`。

    * `phase="round1"`：首轮抽取。**不做增长比限制** —— 首轮命中多少事实就是多少，
      限制它等于"这块内容不许有 4 条知识点"，毫无道理。
    * `phase="reflect"`：反思补充。护栏 4 生效：新增 ≤ `base_count`（首轮条数）× 0.5，
      按 **置信度** 保留（同样置信度按原文顺序），而不是"取前 N 条"（模型输出顺序不等于质量顺序）。
    """
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    n_lines = count_lines(chunk_text)

    for item in list(kps or []):
        summary_auto = False
        if not isinstance(item, dict):
            dropped.append({"reason": "kp_not_object", "summary": normalize(item)[:60]})
            continue
        modality = item.get("modality")
        summary = normalize(item.get("summary"))
        content = item.get("content")
        label = (summary or normalize(content))[:60]

        # 模态合法性 + content 形态：**同一个入口**（`check_content`），不在这里重复判
        ok, why = check_content(modality, content)
        if not ok:
            dropped.append({"reason": why, "summary": label, "modality": str(modality)})
            continue
        if not summary:
            dropped.append({"reason": "summary_missing", "summary": label})
            continue
        # **空壳只认 v7 定义的那一种**：`concept/fact` + summary 与 content 一字不差 +
        # content 去掉书名后基本没剩事实（典型形态：`…参考《某文档》`）。处置是"改判
        # network/graph"，所以这里拒收并在 reason 里指明，交反思重判模态；
        # 其它模态的 summary==content 只是 summary 写得偷懒（v7 自检 7 要求两者不同），
        # 不该丢知识 —— 用确定性兜底摘要，并在返回项里标 `_summary_auto` 供上游记指标。
        if summary == normalize(content):
            if str(modality) == "concept/fact" and _is_shell(body=str(content)):
                dropped.append({"reason": "shell_reference_atom", "summary": label,
                                "hint": "应改判 network/graph"})
                continue
            summary = _fallback_summary(str(content))
            summary_auto = True

        spans, quality, why = build_line_spans(item.get("source_lines"), n_lines, chunk_id)
        if why:
            dropped.append({"reason": why, "summary": label, "detail": quality})
            continue

        sha = content_sha(content)
        dup = next((k for k in kept
                    if k["_content_sha"] == sha
                    or near_duplicate(k["content"], str(content), ratio=near_dup_ratio)),
                   None)
        if dup is not None:
            # 记下"被谁吸收"，供上游/反思做合并（KS 的 `duplicate_of` 语义；ES 侧落到 `cluster_id`）
            dropped.append({"reason": "duplicate", "summary": label,
                            "detail": f"{dup['modality']}@{dup['_content_sha']}"})
            continue

        # `network/graph` 按 (起点, 终点) 去重（v7 硬规则）；完全没有新边的边集直接丢，
        # 有新边才保留（content 不改写 —— 改了会破坏锚定）
        new_edges = 0
        if str(modality) == "network/graph":
            seen = set().union(*[k.get("_edges", set()) for k in kept]) if kept else set()
            pairs = edge_pairs(content)
            new_edges = sum(1 for p in pairs if p not in seen)
            if pairs and new_edges == 0:
                dropped.append({"reason": "duplicate_edge", "summary": label})
                continue

        kept.append({
            "modality": modality,
            "summary": summary,
            "content": content,
            "confidence": float(item.get("confidence") or 0.0),
            "source_line_spans": spans,
            "source_line_quality": quality,
            "_content_sha": sha,
            "_summary_auto": summary_auto,
            "_edges": set(edge_pairs(content)) if str(modality) == "network/graph" else set(),
            "_new_edges": new_edges,
        })

    if phase == "reflect" and base_count > 0 and max_growth_ratio is not None:
        # floor：宁可少留一条，也不越过 0.5 这条线（`round` 会给出上界）
        ceiling = int(math.floor(base_count * float(max_growth_ratio)))
        if len(kept) > ceiling:
            order = sorted(range(len(kept)),
                           key=lambda i: (-kept[i]["confidence"], i))   # 置信度高者优先
            keep_idx = sorted(order[:ceiling])                            # 输出仍按原文顺序
            for i, atom in enumerate(kept):
                if i not in keep_idx:
                    dropped.append({"reason": "growth_cap", "summary": atom["summary"][:60],
                                    "confidence": atom["confidence"]})
            kept = [kept[i] for i in keep_idx]
    return kept, dropped


def _fallback_summary(content: str, limit: int = 25) -> str:
    """`summary` 与 `content` 撞车时的确定性兜底：取首个非结构行的第一句。

    只改 summary，**不动 content**（content 是锚定契约的一部分）。
    """
    for line in str(content).split("\n"):
        body = line.strip().lstrip("-").strip()
        if not body or body.startswith(("关系图:", "实体:", "集合:", "关系:", "表名:",
                                        "规则:", "flowchart", "stateDiagram", "|", "---",
                                        "%%", "备注:", "前置:")):
            continue
        for cut in ("。", "；", ";", "，", ","):
            if cut in body:
                body = body.split(cut)[0]
                break
        return body.strip()[:limit] or normalize(content)[:limit]
    return normalize(content)[:limit]


def _is_shell(body: str) -> bool:
    """是不是"只有一个文档名"的空壳（v7 的 `concept/fact` 空壳判据）。"""
    residual = _SHELL_FILLER.sub("", _BOOK_TITLE.sub("", normalize(body)))
    return len(residual) <= SHELL_RESIDUAL_CHARS


_EDGE_START = re.compile(r"\s*-\s*起点\s*[:：]\s*(.*)")
_EDGE_END = re.compile(r"\s*终点\s*[:：]\s*(.*)")


def edge_pairs(content: Any) -> list[tuple[str, str]]:
    """从 `network/graph` 的 content 里取出 (起点, 终点) 对（KS v7 的去重单位）。"""
    pairs: list[tuple[str, str]] = []
    start = None
    for line in str(content or "").split("\n"):
        m = _EDGE_START.match(line)
        if m:
            start = normalize(m.group(1))
            continue
        m = _EDGE_END.match(line)
        if m and start is not None:
            pairs.append((start, normalize(m.group(1))))
            start = None
    return pairs


def atom_id(doc_id: str, project_id: str = "") -> str:
    """atom_id 作用域前缀规则与 KS `extractor.py` 一致：`project:doc_id:uuid`。"""
    return f"{project_id}:{doc_id}:{uuid.uuid4()}" if project_id else f"{doc_id}:{uuid.uuid4()}"


def to_es_atom(kp: dict[str, Any], *, doc_id: str, project_id: str = "",
               chunk_id: str = "", round: int = 1, tags: list[dict[str, str]] | None = None,
               tag: str = "", path: str = "") -> dict[str, Any]:
    """转成 **KS `atoms` 索引的固定结构**（字段名/类型照 `es_store.py` 的 mapping）。

    只出"抽取侧能产出的字段"：向量字段（`*_vector`）由向量化站点填，`category_*` /
    归并字段由下游填 —— 本函数不多写、也不改名。
    """
    return {
        "atom_id": kp.get("atom_id") or atom_id(doc_id, project_id),
        "doc_id": doc_id,
        "project_id": project_id,
        "summary": kp.get("summary") or "",
        "content": kp.get("content") or "",
        "modality": kp.get("modality") or "",
        "confidence": float(kp.get("confidence") or 0.0),
        "round": int(kp.get("round") or round),
        "source_chunk_ids": [chunk_id] if chunk_id else [],
        "source_line_spans": list(kp.get("source_line_spans") or []),
        "source_line_quality": kp.get("source_line_quality") or "model",
        "trace_source": "extract",
        "tag": tag,
        "tags": list(tags or []),
        "path": path,
    }