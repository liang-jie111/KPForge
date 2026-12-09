"""Chunking-station 标注工具 B：下游抽取质量探针。

**第二个独立标签源。** 与判官（工具 A）不同，它不看"切得好不好看"，而是真的
把每块送去做一次知识抽取，然后看**抽出来的东西质量如何**。这是最贴近真实目标
的判据：分块的唯一目的就是让下游抽取抽得准、抽得全。

判什么：

  - **抽空率**：整块抽不出任何知识点 = 块内没有可用知识（碎块/纯格式块）；
  - **块内多主题**：一块抽出的知识点分属 ≥2 个不同主题词 = 原子性被破坏；
  - **源跨度错位**：知识点声明的位置落不到块内 = 抽取在瞎编（诚实性检查）。

这些指标都是**可直接核对的事实**（抽空、主题数、span 是否在块内），
不是主观打分，所以它作为标签源比判官更硬：判官可能被排版带跑，这个不会。

边界说明：这是**探针**，不是生产抽取链路。它用一条固定 prompt 直接抽，
不接两轮抽取/Schema 选择/反思机制（那些还没实现）。所以它的结论是
"这块能不能抽出干净的知识"，而不是"最终 KP 库的质量"。
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from ..core.tool import ToolRegistry, tool
from ..core.types import (
    Cost, CostClass, ToolErrorCode, ToolFailure, ToolResult,
)
from .structural import Partition

_PROBE_SYSTEM = """你是知识抽取器。从给定的文档块中抽出**原子知识点**。
每个知识点是一条独立可用的知识：一个规则、一个条件、一个流程步骤、一个数值约束。
必须紧贴原文，不要改写、不要推理、不要合并。
每条 `text` 不超过 40 字，`span` 不超过 30 字 —— 输出必须短，否则会被截断。
块里没有可用知识时返回空数组（这是合法答案，不要为了凑数编造）。

只输出一行 JSON：
{"kps": [{"topic": "所属主题词（3-8字）", "text": "知识点原文摘录", "span": "在块内出现的一小段原文"}],
 "multi_topic": false}
multi_topic 表示这块里明显混了多个不同主题。
"""

_PROBE_USER = """文档块（第 {i}/{k} 块，{n}字）：

{text}

只输出那一行 JSON。
"""


def _parse_kps(raw: str) -> tuple[list[dict] | None, bool | None, str]:
    text = (raw or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, None, f"no JSON in probe output: {text[:60]!r}"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return None, None, f"bad JSON: {exc}"
    kps = obj.get("kps")
    if not isinstance(kps, list):
        return None, None, "kps must be a list"
    clean = []
    for kp in kps:
        if not isinstance(kp, dict):
            continue
        clean.append({"topic": str(kp.get("topic", ""))[:20],
                      "text": str(kp.get("text", ""))[:200],
                      "span": str(kp.get("span", ""))[:200]})
    return clean, bool(obj.get("multi_topic")), ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


@tool(
    name="chunk_downstream_quality",
    cost=CostClass.EXPENSIVE_LLM,
    description=(
        "**标签源（下游口径）**：把每个块真的送去做一次知识抽取，再用可核对的事实"
        "衡量切分质量：抽空率、块内多主题、源跨度是否落在块内。"
        "独立于 chunk_score，也独立于判官；这是「这块能不能抽出干净知识」的证据。"
    ),
    params={"type": "object", "properties": {
        "partitions": {"type": "array", "items": {"type": "object"},
                       "description": ">=1 个 partition（同一文档的切分方案）"},
        "max_blocks_per_partition": {"type": "integer", "default": 20,
                                     "description": "每个方案最多探前 N 块（成本封顶）"},
    }, "required": ["partitions"]},
    returns=("per_candidate[{empty_rate,multi_topic_rate,span_miss_rate,"
             "empty_char_rate,mixed_char_rate}] + ranking + degraded"),
    tags=["chunk", "label", "downstream", "kprobe"],
    deterministic=False,
    idempotent=False,
    timeout_s=900.0,
)
def _chunk_downstream_quality(ctx: "RunContext", partitions: list[dict],
                              max_blocks_per_partition: int = 20) -> ToolResult:
    parts = [Partition.from_dict(p) for p in partitions]
    if not parts:
        return ToolResult(ok=False, tool="chunk_downstream_quality",
                          error=ToolFailure(code=ToolErrorCode.INVALID_ARGS,
                                            message="need >= 1 partition").error)
    llm = getattr(ctx, "llm", None)
    if llm is None or not hasattr(llm, "chat"):
        return ToolResult(ok=False, tool="chunk_downstream_quality",
                          error=ToolFailure(code=ToolErrorCode.MODEL_ERROR,
                                            message="no LLM client: probe needs a model").error)

    lock = threading.Lock()
    meter = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    cost = Cost()
    degraded: list[str] = []

    def probe(i: int, k: int, text: str):
        prompt = _PROBE_USER.format(i=i, k=k, n=len(text), text=text)
        try:
            got = llm.chat(prompt, system=_PROBE_SYSTEM, max_tokens=4096)
        except Exception as exc:                       # noqa: BLE001
            return [] , None, f"{type(exc).__name__}: {exc}"
        with lock:
            meter["calls"] += 1
            c = getattr(got, "cost", None)
            if c is not None:
                meter["prompt_tokens"] += getattr(c, "prompt_tokens", 0)
                meter["completion_tokens"] += getattr(c, "completion_tokens", 0)
        kps, multi, why = _parse_kps(getattr(got, "text", ""))
        return (kps or []), multi, why

    per: dict[str, dict] = {}
    detail: dict[str, list] = {}
    for part in parts:
        blocks = part.chunks[:max_blocks_per_partition]
        if len(part.chunks) > max_blocks_per_partition:
            degraded.append(f"{part.candidate}: probed {max_blocks_per_partition}/"
                            f"{len(part.chunks)} blocks only")
        empty = 0
        failed = 0
        total_kp = 0
        multi_topic = 0
        span_miss = 0
        empty_chars = 0        # 抽空块的**字数**（不是块个数）
        mixed_chars = 0        # 混主题块的**字数**
        extra_topics = 0       # Σ(块内不同 topic 数 - 1)：混了多少"额外的主题"
        # 块之间互相独立 -> 并行；串行 29 次调用会把 900s 超时也吃掉大半。
        workers = max(1, int(getattr(ctx.config, "text_capacity", 1) or 1))
        idx = list(enumerate(blocks, start=1))
        if workers > 1 and len(idx) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                got_all = list(pool.map(
                    lambda it: probe(it[0], len(part.chunks), it[1].text), idx))
        else:
            got_all = [probe(i, len(part.chunks), c.text) for i, c in idx]

        rows = []
        for (i, chunk), (kps, mt, why) in zip(idx, got_all):
            block_norm = _norm(chunk.text)
            if why:
                # **仪器失败 ≠ 空块**。上一版把截断/畸形 JSON 记成"这块没知识"，
                # 于是 empty_rate 变成了"输出有多长"的代理，粗块全被判为空 ——
                # 一个纯粹的量测偏差伪装成了下游质量结论。现在从分母里剔除。
                failed += 1
                degraded.append(f"{part.candidate} block {i}: {why}")
                rows.append({"block": i, "chars": len(chunk.text), "n_kp": None,
                             "failed": True, "topics": []})
                continue
            if not kps:
                empty += 1
                empty_chars += len(chunk.text)
            if mt:
                multi_topic += 1
            for kp in kps:
                total_kp += 1
                span = kp.get("span") or ""
                # span 必须能在块内找到，否则是抽取在编（诚实性）
                sp = _norm(span)
                if sp and sp not in block_norm:
                    span_miss += 1

            rows.append({"block": i, "chars": len(chunk.text),
                         "n_kp": len(kps), "multi_topic": bool(mt),
                         "topics": sorted({k["topic"] for k in kps})})
        n_scored = max(1, len(blocks) - failed)   # 分母只含**量出来了**的块
        scored_chars = max(1, sum(r["chars"] for r in rows if not r.get("failed")))
        mixed_from_labels = sum(
            1 for r in rows if len({t for t in r.get("topics") or [] if t}) >= 2)
        for r in rows:
            if r.get("failed"):
                continue
            distinct = len({t for t in r.get("topics") or [] if t})
            if distinct >= 2:
                mixed_chars += r["chars"]
                extra_topics += distinct - 1
        per[part.candidate] = {
            "k": len(part.chunks), "blocks_probed": len(blocks),
            "blocks_scored": n_scored, "blocks_failed": failed,
            "kps": total_kp,
            "kps_per_1000_chars": (round(1000 * total_kp / max(1, sum(
                r["chars"] for r in rows if not r.get("failed"))), 3)),
            # **旧口径（按块计）**：保留是为了让历史数据仍可比，但它对块大小完全不敏感 ——
            # 一个 90 字的块和一个 900 字的块在分母里各算 1。
            "empty_rate": round(empty / n_scored, 4),
            # 主题混杂：优先用**标签去重**（块内有 ≥2 个不同 topic 就是混了），
            # 模型自评的 multi_topic 在实测里恒为 false，没有区分力。
            "multi_topic_rate": round(
                max(mixed_from_labels, multi_topic) / n_scored, 4),
            "multi_topic_source": ("labels" if mixed_from_labels >= multi_topic
                                   else "self_report"),
            # 编造：抽出来的 `span` 必须在块内原文里找得到（诚实性检查）
            "span_miss_rate": round(span_miss / total_kp, 4) if total_kp else None,
            # ---- 新口径（按字数加权 + 千字密度）--------------------------------
            # 动机：把 513 字的一节切成 3 个 90 token 的块，multi_topic_rate 会从
            # 0.5714 掉到 0.3333 —— 不是因为内容变干净了，纯粹因为分母变成了"块数"。
            # 按字数加权后，"一个 90 字的空块"不再等价于"一个 900 字的空块"。
            "scored_chars": scored_chars,
            "empty_char_rate": round(empty_chars / scored_chars, 4),
            "mixed_char_rate": round(mixed_chars / scored_chars, 4),
            "mixed_topics_per_1000_chars": round(1000 * extra_topics / scored_chars, 3),
        }
        detail[part.candidate] = rows

    # 排序：抽空少、多主题少、编造少 => 更好。加性、同单位（都是比率），
    # 所以直接用"1 - 各缺陷率之和"作为序数依据，不做加权魔法。
    #
    # 这里**没有**"跨块重复"这一项：块是连续、不重叠的原文切片，同一句原文不可能
    # 落进两个块；能观测到的相似只可能是原文自己写了两遍（表格 + 正文常见），
    # 那是文档的性质，不是切分的错 —— 计进分数只会让"文档写得啰嗦"冒充"切得坏"。
    def health(c: str) -> float | None:
        r = per[c]
        # 失败的块太多时，这个候选的量测本身不可用 —— 不给分数，而不是给个
        # 看起来能比的数（上一版正是这样把"截断"变成了"质量差"）。
        if r["blocks_failed"] > 0.25 * max(1, r["blocks_probed"]):
            return None
        return round(1.0 - (r["empty_rate"] + r["multi_topic_rate"]
                            + (r["span_miss_rate"] or 0.0))
                    , 6)

    def health_weighted(c: str) -> float | None:
        """按**字数**加权版 health：所有缺陷都换成"占了多少字/多少个 KP"。

        仍然是 `1 - 缺陷之和`，不引入新的权重魔法。三个率都按字数加权，
        所以一个 90 字的空块不再等价于一个 900 字的空块。

        必须诚实的一点：它**不能消除**"切碎更好"这一项 —— 混主题的定义就是"同一块里
        出现 ≥2 个 topic"，切开以后确实不再共存。它做的是让这个收益按**被切走的字数**
        计价，而不是按"块数"计价；真正的反向配重必须来自预算下限门禁
        （`select_partition(floor_tokens=...)`：块要小到没用完预算就不该过 G6）。
        """
        r = per[c]
        if r["blocks_failed"] > 0.25 * max(1, r["blocks_probed"]):
            return None
        return round(1.0 - (r["empty_char_rate"] + r["mixed_char_rate"]
                            + (r["span_miss_rate"] or 0.0))
                    , 6)

    scored = {c: health_weighted(c) for c in per}
    scored_block_rate = {c: health(c) for c in per}
    ranking = sorted((c for c in per if scored[c] is not None),
                     key=lambda c: (-scored[c], c))
    if len(ranking) < len(per):
        degraded.append(
            f"health unavailable for {len(per) - len(ranking)}/{len(per)} candidates "
            f"(too many failed blocks): excluded from ranking, not from reporting")
    return ToolResult(ok=True, tool="chunk_downstream_quality", data={
        "per_candidate": per, "health": scored,
        "health_by_block_rate": scored_block_rate,
        "health_metric": "char_weighted",
        "ranking": ranking, "blocks": detail, "degraded": degraded,
        "cost": {"calls": meter["calls"],
                 "prompt_tokens": meter["prompt_tokens"],
                 "completion_tokens": meter["completion_tokens"]},
        "note": ("探针口径，不是生产抽取链路（两轮抽取/Schema选择/反思尚未实现）；"
                 "结论是'这块能否抽出干净知识'，不是最终 KP 库质量。"),
    }, cost=Cost(prompt_tokens=meter["prompt_tokens"],
                 completion_tokens=meter["completion_tokens"],
                 calls=meter["calls"]))