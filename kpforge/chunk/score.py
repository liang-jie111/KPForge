"""ChunkScore：LI / SD / Pen 三项，**每一个中间量都落盘**。

这条纪律的来历不是洁癖：设计里有一批阈值（w_li/w_sd、tau_li、N、tau_similar）
在真实文档标定前无法定，只能事后扫。如果这里只输出一个最终 ChunkScore，
那么每换一组权重就要重跑一遍模型（LI 是逐 chunk 的前向），标定就永远做不动。

所以本模块的输出被刻意设计成 **replayable**：

    PartitionComponents  --(replay with new params)-->  ChunkScore

`replay_chunkscore()` 只读落盘的分量，不碰模型、不碰文档，毫秒级。

三项定义：

    LI  边界局部性  boundary_localized_delta + pass_rate
    SD  语义区分度  SD_dup（近似重复对，纯字符串） + SD_div（1 - 近似平均余弦）
    Pen 超长惩罚    以 token_limit 为界的最大超出比

    ChunkScore = (w_li * LI + w_sd * SD) * (1 - Pen)
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..core.types import ToolErrorCode, fail
from .structural import estimate_tokens

# ---------------------------------------------------------------- defaults --
DEFAULT_W_BQ = 1.0            # 切点干净度；与 SS 同为 nats/边界
DEFAULT_W_SS = 1.0            # 块内连贯度
DEFAULT_W_SD = 1.0            # SD 已换算成 nats，所以三项同权 = "不预设"哪个更重要
DEFAULT_W_LI = 0.5            # 旧口径权重，仅为读旧快照保留
DEFAULT_TAU_LI = 0.5          # 边界通过门槛；作用在 li_i 上，不是直接在 Δ 上
DEFAULT_TAU_DELTA = 0.5       # li_i = exp(-max(0,Δ)/τ_Δ) 的尺度参数（文档初值 0.5）
# 默认口径 = **设计文档口径**（increment / 增量对数似然）。
#
# 这里曾经默认 contrast，理由写在下面，而那个理由**是错的**：一次 pilot
# （1 篇制度文档、11 条边界）得出
#     contrast  好边界 mean +0.536 < 坏边界 mean +0.796   ？方向正确
#     increment 好边界 mean +0.184 > 坏边界 mean +0.094   ？方向相反
# 但 increment 当时的代码算的是 mean(with)−mean(no_context)，而文档的 Δ 是
# mean(no_context)−mean(with)，**符号相反**；再加上 `passed=delta<=tau` 这条
# 与对比口径配套的规则被两种口径共用，于是「符号读反」被判成了「方向相反」。
# 换成文档口径读那组数：好边界 Δ=−0.184 < 坏边界 Δ=−0.094 → 好边界更干净，
# 文档口径在 pilot 上是**对的**，被判错的是实现。
# 教训：符号约定只能在唯一一处定义，两种口径都必须服从它。
DEFAULT_DELTA_MODE = "increment"
DEFAULT_N_TOKENS = 150        # 边界后取多长的窗口算增量似然
DEFAULT_TAU_SIM = 0.90        # 判为“近似重复”的相似度线
_TOKEN_RE = re.compile(r"\w+|\S")


# ------------------------------------------------------------------ tokens --
def tokenize(text: str) -> list[str]:
    """Cheap deterministic tokenizer shared by every component.

    Deliberately not a real subtokenizer: every stored component is recomputed
    from the SAME tokenization, so replay stays exact even if this changes later
    (the token list is stored alongside the values).
    """
    return _TOKEN_RE.findall(text)


def shingles(tokens: Sequence[str], n: int = 3) -> set[str]:
    if n <= 0:
        return set(tokens)
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


# -------------------------------------------------------------- components --
@dataclass
class BoundaryComponent:
    """一条边界的局部性证据。"""

    index: int                 # 第几条边界（1-based，即 chunk_i 与 chunk_i+1 之间）
    char_pos: int              # 边界在 content_md 里的偏移
    n_tokens: int              # 实际取到的窗口长度（文档尾部可能不足 N）
    # 原始信号。**全库统一一条符号约定：delta 越大 = 边界越脏**（越小越干净）。
    # 约定只在这一处定义，两种口径都必须服从它 —— 这里曾经出过事故：两种口径的
    # 符号相反，却共用了同一条 `passed = delta <= tau_li` 规则，于是「符号读反」
    # 变成了「口径被判为方向相反」，默认口径被换掉，而真实原因是一个符号。
    #   increment （文档口径，默认）= avg_lp(窗口 | 真实前文) - avg_lp(窗口 | 无前文)
    #             即 Δ = log P(w|ctx) − log P(w) = **块首对前块的依赖量**。
    #             窗口是块首 N token（已剥离格式）。
    #             Δ 大 = 前文帮了大忙 = 块首强依赖前块 = 脏；Δ≈0 = 干净；允许为负
    #             （负值表示前文反而降低可预测性，不比 0 更差）。
    #
    #             **注意文档里有一处内部矛盾，这里按依赖量实现**：文档第 621 行把
    #             Δ 写成 log P(w) − log P(w|ctx)，但散文两处都说"Δ 越大越依赖前块
    #             （边界脏）"，且归一化是 li_i=exp(-max(0,Δ)/τ_Δ)、通过判据 li_i ≥ τ_li。
    #             若按公式字面，强依赖边界的 Δ 为**负**，max(0,Δ)=0，li_i 恒为 1，
    #             归一化与通过率整体退化 —— 三者只在"Δ=依赖量"这一种解释下自洽。
    #             所以公式那一行的符号是写反的，散文是对的。
    #   contrast  = avg_lp(边界后窗口) - avg_lp(边界前窗口)；同样 "越大越脏"，
    #             但它比的是两个**不同 span**，不是文档定义，仅作对照口径保留。
    delta: float | None
    passed: bool | None        # li_i >= tau_li 时为 True；li_i 由 delta 单调映射而来
    # li_i = exp(-max(0, delta)/tau_delta) ∈ (0,1]，文档要求的两级归一化中间量。
    # 原始 delta 一并落盘，所以这层映射只是报告口径，不损失信息。
    li_value: float | None = None
    delta_mode: str = DEFAULT_DELTA_MODE
    available: bool = True     # 模型不可用 / 无 logprob 时为 False
    # 这条 delta 条件于多长上下文（token 数）。写进分量，重放与报告才能追溯口径。
    context_tokens: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "char_pos": self.char_pos,
                "n_tokens": self.n_tokens, "delta": self.delta,
                "passed": self.passed, "available": self.available,
                "delta_mode": self.delta_mode,
                "context_tokens": self.context_tokens,
                **({"note": self.note} if self.note else {})}


@dataclass
class DupPair:
    i: int
    j: int
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {"i": self.i, "j": self.j, "similarity": round(self.similarity, 6)}


@dataclass
class DivPair:
    i: int
    j: int
    cosine: float

    def to_dict(self) -> dict[str, Any]:
        return {"i": self.i, "j": self.j, "cosine": round(self.cosine, 6)}


@dataclass
class PartitionComponents:
    """一个候选划分的全部原始分量 —— 这份东西就是重放的输入。"""

    candidate: str
    k: int
    token_limit: int
    chunk_tokens: list[int]
    chunk_chars: list[int]
    # LI
    boundaries: list[BoundaryComponent] = field(default_factory=list)
    li_available: bool = True
    li_unavailable_reason: str = ""
    # SD
    dup_pairs: list[DupPair] = field(default_factory=list)
    all_pair_similarity: list[float] = field(default_factory=list)
    div_pairs: list[DivPair] = field(default_factory=list)
    mean_cosine: float | None = None
    sv_available: bool = True
    sv_unavailable_reason: str = ""
    sv_method: str = ""
    # ---- τ-free 的幅度分量（单位都是 nats/边界，所以权重直接可解释）---- #
    # 切点干净度：BQ = mean(-Δ) over cuts。Δ 越大越脏，所以取负号让它"越大越好"。
    # 块内接缝连贯度：SS = mean(Δ) over internal seams（块内没被切开的相邻单元边界）。
    #   SS 高 = 块内没有漏掉的转折 = 粘得对；SS 低 = 把两个知识单元粘在了一起。
    # 这两项互为对偶：K 增大 → BQ 降（被迫在非转折处切）、SS 升（留下的接缝都连续）；
    # 于是二者之和在 K 上有内点最优，分数不会退化成"只数块数"的尺寸代理。
    bq: float | None = None
    ss: float | None = None
    cut_deltas: list[float] = field(default_factory=list)      # 各切点的 Δ
    seam_deltas: list[float] = field(default_factory=list)     # 各内部接缝的 Δ
    seam_table_source: str = ""    # "shared"（全文档一张表）| "candidate"（各自算）
    mean_abs_delta: float | None = None   # 本文档 Δ 的尺度，用来把 SD 换算成 nats
    # Pen（超长惩罚）不再进入分数，仅作诊断保留
    pen: float = 0.0
    pen_detail: dict[str, Any] = field(default_factory=dict)
    # 结构完整性（原子性/完整性/质量）—— 纯计算，见 structural.partition_integrity
    integrity: dict[str, Any] = field(default_factory=dict)
    # 记下来的口令，用于 identity_check 与追溯
    params: dict[str, Any] = field(default_factory=dict)
    # 构建时算出的那个分数。identity_check 比的是它，而不是再算一遍 ——
    # 否则"重放一致"就只是同一条公式自己跟自己相等，什么也没验证。
    recorded_score: float | None = None
    schema_version: int = 1

    # -- 由分量导出的三项目前值 ------------------------------------------ #

    @property
    def li(self) -> float:
        """委托给唯一实现，别在这里再算一遍。

        **这里曾经漂移过**：property 用 `0.5*通过率 + 0.5*幅度`，而
        `score_from_components` 用纯通过率（幅度项因为恒为常数已被删）。
        结果表格里报的 LI 是 0.632，真正参与打分的 LI 是 1.0 ——
        同一个名字两个数，报告和分数对不上，而且没人会发现。
        """
        got = [b for b in self.boundaries if b.available and b.delta is not None]
        if not got:
            return float("nan")
        value = score_from_components(self)["li"]
        return float("nan") if value is None else float(value)

    @property
    def sd_dup(self) -> float:
        """**近似重复对的占比**（文档口径：计数型），是**缺陷**，越大越差。

        SD_dup = #{pairs with cos > τ_sim} / C(K,2)

        这里曾经是 `1 - 平均相似度`，那是**另一个量**（一个"区分度"式的好处，
        越大越好），却挂在"dup"名字下、又被当成好处直接加进分数 —— 名字、方向、
        用法三处不一致。现在改成文档口径的计数缺陷；入分前统一翻成 (1 - SD_dup)。
        """
        if not self.all_pair_similarity:
            return 0.0
        return round(sum(1 for s in self.all_pair_similarity if s > DEFAULT_TAU_SIM)
                     / len(self.all_pair_similarity), 6)

    @property
    def sd_div(self) -> float:
        """同样委托：这里以前少了 `min(1.0, ...)`，负余弦会让它 >1，
        而打分那边是夹过的 —— 又一个同名两值。"""
        if self.mean_cosine is None:
            return float("nan")
        value = score_from_components(self)["sd_div"]
        return float("nan") if value is None else float(value)

    def chunk_score(self, params: dict[str, Any] | None = None) -> float | None:
        """Delegate to the canonical scorer. Default params = the recorded ones."""
        return score_from_components(self, params)["chunkscore"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate": self.candidate,
            "k": self.k,
            "token_limit": self.token_limit,
            "chunk_tokens": self.chunk_tokens,
            "chunk_chars": self.chunk_chars,
            "params": self.params,
            "li": {
                "available": self.li_available,
                "reason": self.li_unavailable_reason,
                "score": None if math.isnan(self.li) else self.li,
                "boundaries": [b.to_dict() for b in self.boundaries],
            },
            "sd": {
                "dup": self.sd_dup,
                "div": None if math.isnan(self.sd_div) else self.sd_div,
                "mean_cosine": self.mean_cosine,
                "method": self.sv_method,
                "available": self.sv_available,
                "reason": self.sv_unavailable_reason,
                "dup_pairs": [p.to_dict() for p in self.dup_pairs],
                "div_pairs": [p.to_dict() for p in self.div_pairs],
                "all_pair_similarity": [round(x, 6) for x in self.all_pair_similarity],
            },
            "score_terms": {
                "bq": self.bq, "ss": self.ss,
                "mean_abs_delta": self.mean_abs_delta,
                "cut_deltas": [round(x, 6) for x in self.cut_deltas],
                "seam_deltas": [round(x, 6) for x in self.seam_deltas],
                "seam_table_source": self.seam_table_source,
            },
            "pen": {"value": self.pen, **self.pen_detail},
            "integrity": self.integrity,
            "chunkscore": self.recorded_score
            if self.recorded_score is not None else self.chunk_score(),
            # 这个分数**只在 k_span 内可与其他候选比较**：逐边界加性求和 → 不同 K
            # 项数不同，不在同一量纲。实测 m3（K=4，吞掉两节）1.5761 击败原稿
            # （K=6）1.4532。跨 K 的语义评判只有下游 probe（见 select._rank_rows）。
            "k_span": [max(1, self.k - 1), self.k + 1],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PartitionComponents":
        li = data.get("li") or {}
        sd = data.get("sd") or {}
        return cls(
            candidate=str(data.get("candidate") or ""),
            k=int(data.get("k") or 0),
            token_limit=int(data.get("token_limit") or 0),
            chunk_tokens=list(data.get("chunk_tokens") or []),
            chunk_chars=list(data.get("chunk_chars") or []),
            boundaries=[BoundaryComponent(
                index=int(b.get("index") or 0),
                char_pos=int(b.get("char_pos") or 0),
                n_tokens=int(b.get("n_tokens") or 0),
                delta=b.get("delta"), passed=b.get("passed"),
                available=bool(b.get("available", True)),
                delta_mode=str(b.get("delta_mode") or "increment"),
                context_tokens=int(b.get("context_tokens") or 0),
                note=str(b.get("note") or ""))
                for b in (li.get("boundaries") or [])],
            li_available=bool(li.get("available", True)),
            li_unavailable_reason=str(li.get("reason") or ""),
            dup_pairs=[DupPair(int(p["i"]), int(p["j"]), float(p["similarity"]))
                       for p in (sd.get("dup_pairs") or [])],
            all_pair_similarity=[float(x) for x in (sd.get("all_pair_similarity") or [])],
            div_pairs=[DivPair(int(p["i"]), int(p["j"]), float(p["cosine"]))
                       for p in (sd.get("div_pairs") or [])],
            mean_cosine=sd.get("mean_cosine"),
            sv_available=bool(sd.get("available", True)),
            sv_unavailable_reason=str(sd.get("reason") or ""),
            sv_method=str(sd.get("method") or ""),
            pen=float((data.get("pen") or {}).get("value") or 0.0),
            pen_detail={k: v for k, v in (data.get("pen") or {}).items()
                        if k != "value"},
            integrity=dict(data.get("integrity") or {}),
            bq=(data.get("score_terms") or {}).get("bq"),
            ss=(data.get("score_terms") or {}).get("ss"),
            mean_abs_delta=(data.get("score_terms") or {}).get("mean_abs_delta"),
            cut_deltas=list((data.get("score_terms") or {}).get("cut_deltas") or []),
            seam_deltas=list((data.get("score_terms") or {}).get("seam_deltas") or []),
            seam_table_source=str(
                (data.get("score_terms") or {}).get("seam_table_source") or ""),
            params=dict(data.get("params") or {}),
            recorded_score=data.get("chunkscore"),
            schema_version=int(data.get("schema_version") or 1),
        )


# ------------------------------------------------------------ component calcs --
def compute_dup(chunk_texts: Sequence[str], *, n: int = 3) -> tuple[list[DupPair], list[float]]:
    """近似重复对 + 全部两两相似度。纯字符串，零成本。"""
    sets = [shingles(tokenize(t), n) for t in chunk_texts]
    pairs: list[DupPair] = []
    sims: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            s = jaccard(sets[i], sets[j])
            sims.append(s)
            pairs.append(DupPair(i, j, s))
    return pairs, sims


def compute_pen(chunk_tokens: Sequence[int], token_limit: int, *,
                atomic_over: Sequence[bool] | None = None
                ) -> tuple[float, dict[str, Any]]:
    """超长惩罚：以 token_limit 为界的最大超出比。

    `atomic_over[i]=True` 的块**豁免惩罚**。理由是这两条策略互相冲突：
    chunking 被明令禁止切开表格（切开就丢表头、破坏行结构），所以那些超长表格
    不是"切分策略的失败"，而是**被规则强制的结果**。同一个指标既禁止切表、
    又惩罚表太大，等于给所有候选加一个常数 —— 实测一份含 3029-token 表格的
    文档，4/5 个候选的 Pen 全部撞到上限 1.0，分数直接二值化成 0，
    于是 corr=-0.558 只是"唯一非零的候选恰好 T_max 最大"的假达标。

    豁免后这些块仍然在 detail 里列出来（`atomic_over_limit`），只是不扣分：
    报告要能解释"为什么这块超长却不罚"，而不是让读者去猜。
    其余块保持线性口径 `min(1, (t-limit)/limit)`。
    """
    if token_limit <= 0 or not chunk_tokens:
        return 0.0, {"over_limit": [], "max_ratio": 0.0, "limit": token_limit}
    flags0 = list(atomic_over) if atomic_over is not None else []
    atomic_idx0 = [i for i, t in enumerate(chunk_tokens)
                   if t > token_limit and i < len(flags0) and flags0[i]]
    over = [(i, t) for i, t in enumerate(chunk_tokens)
            if t > token_limit and not (i < len(flags0) and flags0[i])]
    if not over:
        detail = {"over_limit": [], "max_ratio": 0.0, "limit": token_limit}
        if atomic_idx0:
            detail["atomic_over_limit"] = atomic_idx0
            detail["atomic_note"] = ("这些超长块是表格原子保留的，按约定豁免惩罚；"
                                     "它们不是候选之间的差异来源")
        return 0.0, detail
    worst = max((t - token_limit) / token_limit for _, t in over)
    pen = min(1.0, worst)
    detail = {"over_limit": [{"i": i, "tokens": t} for i, t in over],
              "max_ratio": round(worst, 6), "limit": token_limit}
    if atomic_idx0:
        detail["atomic_over_limit"] = atomic_idx0
        detail["atomic_note"] = ("这些超长块是表格原子保留的，按约定豁免惩罚；"
                                 "上面的 over_limit 只包含真正扣分的块")
    return round(pen, 6), detail


# 可插拔的向量化：默认给一个确定性、零依赖的替身，避免“没接模型就整块不可用”
EmbedFn = Callable[[Sequence[str]], list[list[float]]]


def hash_ngram_embedder(dim: int = 256, n: int = 3) -> EmbedFn:
    """确定性 hash-ngram 向量（明确标注为 v0 替身，不是设计里的语义嵌入）。

    它存在的唯一理由：让 SD_div 的**结构与重放**先跑通。接上真 embedding 之后
    只需换函数，分量格式不用动。凡是它算出来的数，method 字段都会写明来历。
    """

    def embed(texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * dim
            grams = shingles(tokenize(text), n) or {text}
            for gram in grams:
                h = hash(gram)
                vec[h % dim] += 1.0 if (h >> 16) % 2 == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    return embed


def compute_div(chunk_texts: Sequence[str], *, embed: EmbedFn | None,
                embed_label: str | None = None) -> tuple[
        list[DivPair], float | None, bool, str, str]:
    """两两余弦与平均值。embed=None 时 SD_div 明确不可用。

    `embed_label` 必须区分**真模型**与**替身**：替身（hash_ngram_embedder）算出来的
    余弦可以为负，于是 `SD_div = 1 - mean_cos` 会超过 1 —— 越界本身就是
    "这不是真嵌入"的信号。以前两者都被标成 "embed"，等于把替身洗成了真模型。
    """
    if embed is None:
        return [], None, False, "no embedder configured", ""
    if len(chunk_texts) < 2:
        # K=1 没有"块间"可言。给 1.0 等于凭空造一个满分区分度 ——
        # 必须标不可用，让上层知道这一项没算，而不是算出来很好看。
        return [], None, False, "fewer than 2 chunks: no inter-chunk diversity exists", ""
    vecs = embed(chunk_texts)
    pairs: list[DivPair] = []
    cosines: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            dot = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            cosines.append(dot)
            pairs.append(DivPair(i, j, round(dot, 6)))
    mean = sum(cosines) / len(cosines) if cosines else 0.0
    name = embed_label or getattr(embed, "__name__", "custom")
    return pairs, round(mean, 6), True, "", name


def compute_li(
    doc_text: str,
    boundaries: Sequence[int],
    *,
    logprob_fn: Callable[[str, int], tuple[list[float] | None, str]],
    n_tokens: int = DEFAULT_N_TOKENS,
    tau_li: float = DEFAULT_TAU_LI,
    context_tokens: int = 512,
    delta_mode: str = DEFAULT_DELTA_MODE,
    tau_delta: float = DEFAULT_TAU_DELTA,
    max_workers: int = 1,
) -> list[BoundaryComponent]:
    """逐边界计算边界局部性信号。

    `logprob_fn(prefix_text, n_tokens)` 返回 prefix 最后 n_tokens 个 token 的 logprob，
    且必须**投喂带真实前文的文本** —— echo 语义下每个 token 的条件是它前面的全部
    内容，只发窗口会让似然失去上下文。

    两种口径都实现并落盘（`delta_mode`），因为它们对"好边界"的定义不同：

      contrast   avg_lp(后窗) - avg_lp(前窗)   （默认）
                 直觉是"切过去之后更难预测"。实测在结构化文档上 Δ 恒为正
                 （标题这类套话恰恰很好预测），但**排序方向是对的**：
                 好边界 Δ 更低。所以口径是"越低越好"，不是"小于负值才通过"。

      increment  avg_lp(窗口 | 真实前文) - avg_lp(窗口 | 无前文)
                 即"前文帮了多少"。设计里说的"增量对数似然"就是这个意思：
                 切在连贯段落中间 -> 前文很有用 -> 增量大 -> 坏边界；
                 切在真实话题转换处 -> 前文帮不上 -> 增量接近 0 -> 好边界。
                 这个口径不依赖"文档长什么样"，符号稳定。

    上下文长度显式封顶（`context_tokens`）：每个候选要 K 次前向，上下文长度直接
    等于成本。封顶后把条件长度记进分量，而不是假装用到了全前缀。
    """
    def work(item: tuple[int, int]) -> BoundaryComponent:
        idx, pos = item
        return _li_one(idx, pos, doc_text=doc_text, logprob_fn=logprob_fn,
                       n_tokens=n_tokens, tau_li=tau_li,
                       context_tokens=context_tokens, delta_mode=delta_mode,
                       tau_delta=tau_delta)

    items = list(enumerate(boundaries, start=1))
    if max_workers > 1 and len(items) > 1:
        # 边界之间互相独立，所以并行是安全的；`map` 保证返回顺序与入参一致，
        # 于是并行不会改变任何数值，只改变墙钟时间。
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(work, items))
    return [work(it) for it in items]


def _li_value_of(delta: float, tau_delta: float) -> float:
    """`li_i = exp(-max(0, Δ)/τ_Δ)` ∈ (0,1] —— 文档要求的两级归一化。

    **唯一实现**。build 时用它判 passed，重放时用它算通过率，报表也用它。
    之前这三处各算各的，出现了"表格里的 LI=0.632、打分用的 LI=1.0"的事故。
    """
    if tau_delta <= 0:
        tau_delta = DEFAULT_TAU_DELTA
    return round(math.exp(-max(0.0, float(delta)) / tau_delta), 6)


def _li_one(idx: int, pos: int, *, doc_text: str,
            logprob_fn: Callable[[str, int], tuple[list[float] | None, str]],
            n_tokens: int, tau_li: float, context_tokens: int,
            delta_mode: str, tau_delta: float = DEFAULT_TAU_DELTA) -> "BoundaryComponent":
    """单条边界的 LI 计算（可并行调用，不共享可变状态）。

    与文档口径对齐的三件事：

    1. **块首先剥离格式前缀**（`strip_leading_format`）。不剥离时 Δ 主要在测
       "这里换了个标题/换了个列表符号"，这会让条款类文档的 Δ 恒定偏负 ——
       实测后果是所有边界一起通过、LI 饱和成 1.0、指标失去区分力。
    2. **Δ = log P(窗口) − log P(窗口 | 真实前文)**（`increment` 口径），
       不依赖"文档长什么样"，符号稳定，且越大越脏。
    3. **两级归一化**：`li_i = exp(−max(0,Δ)/τ_Δ)`，再判 `li_i ≥ τ_li`。
       两级参数只以乘积出现（exp 单调），所以有效阈值是 Δ ≤ −τ_Δ·ln τ_li。
    """
    # 留出剥离余量：先拿 2N 的原始切片，剥掉块首格式，再截到 N 个 token。
    raw_slice = doc_text[pos:pos + _chars_for_tokens(doc_text[pos:], n_tokens * 2)]
    window = strip_leading_format(raw_slice)
    n_after = min(n_tokens, len(tokenize(window)))
    if n_after == 0:
        return BoundaryComponent(
            index=idx, char_pos=pos, n_tokens=0, delta=None, passed=None,
            available=False, delta_mode=delta_mode,
            note="no tokens after boundary")
    window = window[:_chars_for_tokens(window, n_after)]

    with_ctx = _bounded_prefix(doc_text, pos, len(doc_text),
                               context_tokens, sent_window=window)
    with_lp, why_w = logprob_fn(with_ctx, n_after)
    if not with_lp:
        return BoundaryComponent(
            index=idx, char_pos=pos, n_tokens=n_after, delta=None, passed=None,
            available=False, delta_mode=delta_mode,
            note=why_w or "no logprobs")

    if delta_mode == "contrast":
        n_before = min(n_tokens, estimate_tokens(doc_text[:pos]))
        before_start = pos - _chars_for_tokens(doc_text[:pos], n_before)
        before = _bounded_prefix(doc_text, before_start, pos, context_tokens)
        before_lp, why_b = logprob_fn(before, n_before)
        if not before_lp:
            return BoundaryComponent(
                index=idx, char_pos=pos, n_tokens=n_after, delta=None,
                passed=None, available=False, delta_mode=delta_mode,
                note=why_b or "no logprobs (before window)")
        delta = round(sum(with_lp) / len(with_lp)
                      - sum(before_lp) / len(before_lp), 6)
    else:
        # 文档口径：无前文 vs 有前文，比的是**同一批 token**。
        # 首个 token 没有前文（无前文路的第一 token 缺上下文），两路都跳过它。
        no_lp, why_n = logprob_fn(window, n_after)
        if not no_lp:
            return BoundaryComponent(
                index=idx, char_pos=pos, n_tokens=n_after, delta=None,
                passed=None, available=False, delta_mode=delta_mode,
                note=why_n or "no logprobs (no-context window)")
        a, b = list(with_lp[1:]), list(no_lp[1:])
        m = min(len(a), len(b))
        if m == 0:
            return BoundaryComponent(
                index=idx, char_pos=pos, n_tokens=n_after, delta=None,
                passed=None, available=False, delta_mode=delta_mode,
                note="window too short to compare after dropping the first token")
        a, b = a[len(a) - m:], b[len(b) - m:]
        # Δ = log P(w|ctx) − log P(w) = mean(with_lp) − mean(no_lp)（依赖量）。
        # 这一行符号曾反复：先是按依赖量写对，后被"文档公式字面"改成反号，
        # 而文档公式与它自己的散文/归一化/通过判据相互矛盾（见上）。
        # 结论：以**依赖量**为准 —— 它是唯一让三处自洽的解释。
        delta = round(sum(a) / m - sum(b) / m, 6)

    li_value = _li_value_of(delta, tau_delta)
    return BoundaryComponent(
        index=idx, char_pos=pos, n_tokens=n_after, delta=delta,
        passed=li_value >= tau_li, delta_mode=delta_mode, li_value=li_value,
        context_tokens=context_tokens)


def _chars_for_tokens(text: str, n_tokens: int) -> int:
    """text 末尾约 n_tokens 个 token 对应的字符数。

    **单位必须只有一套。** 这里曾经用 `tokenize`（粗粒度短语切分）来数 token，
    而预算和成本核算用 `estimate_tokens`（CJK≈1.05 token/字）—— 两套单位，
    结果"512 token 上下文"实际投喂了两千多 token，LI 的 prompt 平均 2081 token，
    是设计预算(512+150)的三倍。把一台推理端点一次性灌爆就是这么来的。
    """
    if n_tokens <= 0 or not text:
        return 0
    total = estimate_tokens(text)
    if total <= n_tokens:
        return len(text)
    lo, hi = 0, len(text)          # 二分找最小 k，使末 k 字符的估算 >= n_tokens
    while lo < hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[len(text) - mid:]) >= n_tokens:
            hi = mid
        else:
            lo = mid + 1
    return lo


_CN_SECTION_RE = re.compile(r"^[一二三四五六七八九十百]+、")
_MD_HEAD = re.compile(r"^#{1,6}\s*\S")
_BOLD_ONLY = re.compile(r"^\*\*[^*]{1,58}\*\*$")
_CLAUSE_HEAD = re.compile(r"^第[一二三四五六七八九十百0-9]+[章节条部分]\s")
_NUM_HEAD = re.compile(r"^\d+(\.\d+)+\s")          # 2.3 / 2.3.1 多级编号才是标题
_LEAD_BULLET = re.compile(
    r"^(?:[-•*·–]\s*|\d+\s*[.、)]\s*|（[一二三四五六七八九十\d]+）\s*"
    r"|\([一二三四五六七八九十\d]+\)\s*)")
_LEAD_PIPE = re.compile(r"^\|+\s*")
_TABLE_SEP = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")


def _is_heading_line(line: str, *, max_chars: int = 60) -> bool:
    """这一**整行**是不是纯粹的标题行（丢整行，而不是只剥符号）。

    区分标题行与列表项是必须的：`2.3 范围` 是标题（丢整行），而 `1. 编号项内容`
    是列表项（只剥 "1." 前缀，正文要留）。两者都能用正则匹配数字开头，混淆了就会
    把正文整行删掉。
    """
    text = line.strip()
    if not text or len(text) > max_chars:
        return False
    if _MD_HEAD.match(text) or _BOLD_ONLY.match(text) or _CN_SECTION_RE.match(text):
        return True
    if _CLAUSE_HEAD.match(text) or _NUM_HEAD.match(text):
        return True
    return False


def strip_leading_format(text: str, *, max_heading_lines: int = 2) -> str:
    """剥离**块首的格式前缀**：标题行、列表符号、表格竖线、编号前缀。

    设计文档要求：剥离后再算 Δ，否则 "LI 主要度量'格式是否变化'而非'语义是否依赖'，
    对条款/FAQ/表格类文档构成系统性混淆"。这次混淆在实测里是真实存在的：c1 的每条
    边界都正落在标题行或列表符号前，而这些是 PPL 最敏感的 token —— 于是 Δ 恒定偏负、
    所有边界一起"通过"、LI 饱和成 1.0，指标失去区分力。所以这不是可选清洗，
    而是**仪器的量程校准**。

    三类处理，语义不同：
      - 块首整行是标题（`# xxx` / `**xxx**` / `一、xxx` / `第4条` / `2.3 xxx`）
        → 丢整行：这行对前文没有语义依赖，留着只会让 Δ 反映"这里换了个标题"。
      - 表格分隔行 `|---|---|` → 纯格式，丢弃。
      - 行内列表符号 / 表格竖线 / 单级编号 → 只剥符号，正文保留。
    只处理开头，不做全局清洗：块身内部的编号是正文的一部分。
    """
    if not text.strip():
        return text
    lines = text.split("\n")
    dropped = 0
    while dropped < len(lines) and dropped < max_heading_lines + 2:
        cur = lines[dropped]
        if _TABLE_SEP.match(cur.strip()):
            dropped += 1
            continue
        if (_is_heading_line(cur) and dropped < max_heading_lines
                and len(lines) > dropped + 1):
            dropped += 1
            continue
        break
    kept = lines[dropped:]
    if not kept:
        return text
    first = _LEAD_PIPE.sub("", kept[0].lstrip())
    first = _LEAD_BULLET.sub("", first)
    kept[0] = first
    out = "\n".join(kept)
    return out if out.strip() else text


def _bounded_prefix(doc_text: str, start: int, end: int,
                    context_tokens: int, *, sent_window: str | None = None) -> str:
    """构造投喂文本 = 有界上下文 + 目标窗口 `doc_text[start:end]`。

    **这里曾经有个严重 bug**：老实现返回 `context + doc_text[pos:]`，也就是边界后的
    *整篇剩文*；而 `logprobs_of` 取最后 n 个 token —— 于是每个边界实际打分的是
    **文档末尾**那 150 个 token，与边界毫无关系，Δ 全部无意义。
    echo 语义要求"窗口必须是投喂文本的末尾"，所以喂给模型的文本必须以窗口结尾。
    """
    window = doc_text[start:end] if sent_window is None else sent_window
    ctx_chars = 0
    if context_tokens > 0 and start > 0:
        head = doc_text[:start]
        ctx_chars = _chars_for_tokens(head, context_tokens)
    context = doc_text[max(0, start - ctx_chars):start] if ctx_chars else ""
    prefix = context + window
    # 硬护栏：投喂量一旦明显超出 (上下文预算 + 窗口)，说明又有哪里在偷偷放大。
    # 报错而不是静默截断 —— 截断会悄悄改变 LI 的语义，让分数变得不可解释。
    budget = context_tokens + max(1, estimate_tokens(window))
    fed = estimate_tokens(prefix)
    if fed > budget * 2:
        raise ValueError(
            f"LI prefix over budget: fed ~{fed} tokens vs budget ~{budget} "
            f"(context_tokens={context_tokens}); this is a sizing bug, not a value")
    return prefix


def score_from_components(comp: "PartitionComponents",
                          params: dict[str, Any] | None = None) -> dict[str, Any]:
    """**ChunkScore 的唯一实现**（重放与落盘都调它）。

    定义（τ-free，幅度版）：

        BQ = mean(-Δ) over cuts          [nats]  切点干净度       越大越好
        SS = mean(Δ)  over internal seams[nats]  块内连贯度       越大越好
        ChunkScore = w_bq*BQ + w_ss*SS + w_sd*(mean|Δ|)*SD

    **这是一个偏好序，不是一把尺子。** 它只用来在同一篇文档的候选之间排序，
    不声称某个切分的"绝对好坏"——那个数我们不知道，也不该假装知道。
    于是：不需要标定、没有 τ、也没有绝对阈值门禁。

    三条设计要点：

    1. **加性，不乘性。** 乘性项是合取语义，一项为 0 就把整个分数归零 ——
       上一版的 (1-Pen) 已经用实测演示过：4/5 个候选的分数被精确打成 0，
       整张表失去意义。加性项让每项各自贡献，权重可离线扫。
    2. **不加绝对值，保留符号。** Δ>0 = 块首依赖前块 = 脏；Δ<0 = 干净。
       符号本身是信息，`|Δ|` 会把它扔掉。BQ 取负号是把"越脏越差"翻成"越大越好"，
       而不是取绝对值。
    3. **两项互为对偶，因此 K 中性。** 只有 BQ 时分数随 K 单调下降（偏好粗块），
       只有 SS 时随 K 单调上升（偏好碎块），两项相加才有内点最优。所以 SS 一缺，
       分数就退回尺寸代理 —— 此时**不给分**，由调用方如实标注（见下）。

    Pen（超长惩罚）**不参与分数**：上游切分器已保证非原子块不超 T_max，
    实测该项恒为 0（连 sentence/line/hard 强制切分都是 0 次），留着只是假装在起作用。
    它作为诊断量仍然落盘。
    """
    params = {**(comp.params or {}), **(params or {})}
    w_bq = float(params.get("w_bq", DEFAULT_W_BQ))
    w_ss = float(params.get("w_ss", DEFAULT_W_SS))
    w_sd = float(params.get("w_sd", DEFAULT_W_SD))
    tau_li = float(params.get("tau_li", DEFAULT_TAU_LI))
    tau_delta = float(params.get("tau_delta", DEFAULT_TAU_DELTA))
    tau_sim = float(params.get("tau_sim", DEFAULT_TAU_SIM))

    # ---- LI 的通过率（报告口径，文档要求的 K 无关比率估计量）---- #
    got = [b for b in comp.boundaries if b.available and b.delta is not None]
    li_values = [_li_value_of(b.delta, tau_delta) for b in got]
    li: float | None = (round(sum(1 for v in li_values if v >= tau_li) / len(li_values), 6)
                        if li_values else None)

    # ---- SD ---- #
    sd_div = None if comp.mean_cosine is None else round(
        min(1.0, max(0.0, 1.0 - comp.mean_cosine)), 6)
    if sd_div is None:
        # SD_dup 是缺陷（重复对占比），入分前翻成 (1 - SD_dup) 才是"越大越好"
        sd, sd_source = round(1.0 - comp.sd_dup, 6), "dup"
    else:
        sd, sd_source = sd_div, "div"

    # ---- 幅度项 ---- #
    bq = comp.bq if comp.bq is not None else (
        round(-sum(comp.cut_deltas) / len(comp.cut_deltas), 6)
        if comp.cut_deltas else None)
    ss = comp.ss if comp.ss is not None else (
        round(sum(comp.seam_deltas) / len(comp.seam_deltas), 6)
        if comp.seam_deltas else None)
    # **换汇率必须是文档级常数**，不能取候选自己的 mean|Δ|。
    # 后者不是"单位换算"，而是把一个与边界质量无关的量加进了分数：实测同一批候选的
    # mean|Δ| 在 0.578~0.615 之间浮动（c2 0.578 / c1 族 0.597 / c3 0.615），
    # 于是 c3 仅凭这个常数就压过了 SE 更好的 c2 —— 排序第一名由换汇率决定，不是边界质量。
    # 正确的语义是：SD ∈ [0,1] 是无量纲收益，"1 单位 SD 值多少 nats"由**整篇文档**的
    # Δ 尺度给出（chunk_score 用全文档接缝表算一次，传给每个候选）。
    scale = params.get("delta_scale")
    scale_source = "document" if scale is not None else "candidate"
    if scale is None:
        scale = comp.mean_abs_delta
    if scale is None and (comp.cut_deltas or comp.seam_deltas):
        allv = list(comp.cut_deltas) + list(comp.seam_deltas)
        scale = round(sum(abs(x) for x in allv) / len(allv), 6) if allv else None
        scale_source = "candidate"

    undefined = ""
    if comp.k < 2 or bq is None:
        undefined = "K<2: no boundary, BQ undefined (doc: chunkscore_undefined)"
    elif ss is None:
        # SS 缺失时分数会退化成尺寸代理，所以**拒绝给分**，而不是给一个能排序的数。
        undefined = ("SS undefined: no internal seam sample. A BQ-only score is "
                     "monotone in K, i.e. exactly the size proxy the design forbids")
    elif sd is None:
        undefined = "SD undefined: no embedding and no pairwise similarity"

    score = None
    if not undefined:
        sd_nats = float(sd) * (float(scale) if scale else 0.0)
        score = round(w_bq * float(bq) + w_ss * float(ss) + w_sd * sd_nats, 6)

    return {"candidate": comp.candidate, "k": comp.k, "li": li,
            "bq": bq, "ss": ss, "sd": round(sd, 6), "sd_source": sd_source,
            "sd_dup": comp.sd_dup, "sd_div": sd_div,
            "sd_in_nats": (round(float(sd) * float(scale), 6)
                           if (sd is not None and scale) else None),
            "delta_scale": scale,
            "delta_scale_source": scale_source,
            "se": (round(float(bq) + float(ss), 6)
                   if (bq is not None and ss is not None) else None),
            "cut_deltas": [round(x, 6) for x in comp.cut_deltas],
            "seam_deltas": [round(x, 6) for x in comp.seam_deltas],
            "pen": comp.pen,
            "chunkscore": score,
            "chunkscore_undefined": undefined,
            "params_used": {"w_bq": w_bq, "w_ss": w_ss, "w_sd": w_sd,
                            "tau_li": tau_li, "tau_delta": tau_delta,
                            "tau_sim": tau_sim}}


def build_components(
    doc_text: str,
    partition: Any,
    *,
    logprob_fn: Callable[[str, int, int], tuple[list[float] | None, str]] | None = None,
    embed: EmbedFn | None = None,
    token_limit: int = 2000,
    n_tokens: int = DEFAULT_N_TOKENS,
    tau_li: float = DEFAULT_TAU_LI,
    context_tokens: int = 512,
    delta_mode: str = DEFAULT_DELTA_MODE,
    w_bq: float = DEFAULT_W_BQ,
    w_ss: float = DEFAULT_W_SS,
    w_sd: float = DEFAULT_W_SD,
    max_workers: int = 1,
    embed_label: str | None = None,
    integrity: dict[str, Any] | None = None,
    tau_delta: float = DEFAULT_TAU_DELTA,
    seam_table: dict[int, "BoundaryComponent"] | None = None,
    internal_seams: Sequence[int] | None = None,
    delta_scale: float | None = None,
) -> PartitionComponents:
    """把一个划分变成可重放的分量集。"""
    chunks = list(partition.chunks)
    texts = [c.text for c in chunks]
    comp = PartitionComponents(
        candidate=getattr(partition, "candidate", "unknown"),
        k=len(chunks),
        token_limit=token_limit,
        chunk_tokens=[estimate_tokens(c.text) for c in chunks],
        chunk_chars=[len(c.text) for c in chunks],
        params={"n_tokens": n_tokens, "tau_li": tau_li, "tau_delta": tau_delta,
                "tau_sim": DEFAULT_TAU_SIM,
                "w_bq": w_bq, "w_ss": w_ss, "w_sd": w_sd,
                "token_limit": token_limit, "delta_mode": delta_mode,
                "context_tokens": context_tokens},
        integrity=dict(integrity or {}),
    )

    # LI
    if seam_table:
        # 查表：切点就是表里的位置，不必再算一遍（这是接缝表架构的红利之一）
        comp.boundaries = []
        for i, pos in enumerate((c.start for c in chunks[1:]), start=1):
            b = seam_table.get(pos)
            if b is None:
                comp.boundaries.append(BoundaryComponent(
                    index=i, char_pos=pos, n_tokens=0, delta=None, passed=None,
                    available=False, note="position missing from the seam table"))
            else:
                comp.boundaries.append(BoundaryComponent(
                    index=i, char_pos=pos, n_tokens=b.n_tokens, delta=b.delta,
                    passed=b.passed, delta_mode=b.delta_mode,
                    available=b.available, li_value=b.li_value,
                    context_tokens=b.context_tokens, note=b.note))
        if not any(x.available for x in comp.boundaries):
            comp.li_available = False
            comp.li_unavailable_reason = "no boundary in the seam table produced logprobs"
    elif logprob_fn is None:
        comp.li_available = False
        comp.li_unavailable_reason = "no logprob provider"
        comp.boundaries = [BoundaryComponent(
            index=i, char_pos=c.start, n_tokens=0, delta=None, passed=None,
            available=False, note="no logprob provider")
            for i, c in enumerate(chunks[1:], start=1)]
    else:
        comp.boundaries = compute_li(doc_text, [c.start for c in chunks[1:]],
                                     logprob_fn=logprob_fn, n_tokens=n_tokens,
                                     tau_li=tau_li,
                                     context_tokens=context_tokens,
                                     delta_mode=delta_mode,
                                     max_workers=max_workers)
        if not any(b.available for b in comp.boundaries):
            comp.li_available = False
            comp.li_unavailable_reason = "no boundary produced logprobs"

    # ---- BQ / SS（幅度项）---- #
    # 共享接缝表：整篇文档的每个单元边界都算过一次 Δ，各候选直接查表。
    # 这样成本是 O(文档接缝数) 且**与候选数无关**，加候选不花钱。
    table = seam_table or {}
    cut_pos = [c.start for c in chunks[1:]]
    if table:
        cuts = [table[p].delta for p in cut_pos
                if p in table and table[p].available and table[p].delta is not None]
        comp.cut_deltas = [float(x) for x in cuts]
        comp.bq = (round(-sum(comp.cut_deltas) / len(comp.cut_deltas), 6)
                   if comp.cut_deltas else None)
        cuts_set = set(cut_pos)
        seams: list[float] = []
        for pos in (internal_seams if internal_seams is not None else sorted(table)):
            b = table.get(pos)
            if b is None or not b.available or b.delta is None or pos in cuts_set:
                continue
            for c in chunks:
                if c.start < pos < c.end:
                    seams.append(float(b.delta))
                    break
        comp.seam_deltas = seams
        comp.ss = round(sum(seams) / len(seams), 6) if seams else None
        comp.seam_table_source = "shared"
        vals = [abs(x) for x in comp.cut_deltas] + [abs(x) for x in comp.seam_deltas]
        comp.mean_abs_delta = round(sum(vals) / len(vals), 6) if vals else None
    else:
        comp.cut_deltas = [float(b.delta) for b in comp.boundaries
                           if b.available and b.delta is not None]
        comp.bq = (round(-sum(comp.cut_deltas) / len(comp.cut_deltas), 6)
                   if comp.cut_deltas else None)
        # 没有共享表时 SS 不可得 -> score_from_components 会拒绝给分。
        # 这是刻意的：只有 BQ 的分数随 K 单调，正是设计禁止的尺寸代理。
        comp.ss = None
        comp.seam_table_source = "candidate"
        vals = [abs(x) for x in comp.cut_deltas]
        comp.mean_abs_delta = round(sum(vals) / len(vals), 6) if vals else None

    # SD_dup
    comp.dup_pairs, comp.all_pair_similarity = compute_dup(texts)
    # SD_div
    (comp.div_pairs, comp.mean_cosine, comp.sv_available,
     comp.sv_unavailable_reason, comp.sv_method) = compute_div(
        texts, embed=embed, embed_label=embed_label)
    # Pen
    atomic_flags = [bool((getattr(c, "meta", None) or {}).get("split_kind")
                         == "table_atomic") for c in chunks]
    comp.pen, comp.pen_detail = compute_pen(comp.chunk_tokens, token_limit,
                                            atomic_over=atomic_flags)
    # **顺序很重要**：recorded_score 必须与将来重放用的是同一套 params。
    # 之前的坑是：这里先算 recorded_score，工具层事后才注入文档级换汇率 delta_scale，
    # 于是 identity_check 每次都对不上（0.7058 vs 0.6793，差的正好是换汇率之差）。
    if delta_scale is not None:
        comp.params["delta_scale"] = delta_scale
        comp.params["delta_scale_source"] = "document"
    comp.recorded_score = score_from_components(comp)["chunkscore"]
    return comp


def score_partitions(components: Iterable[PartitionComponents], *,
                     w_bq: float = DEFAULT_W_BQ,
                     w_ss: float = DEFAULT_W_SS,
                     w_sd: float = DEFAULT_W_SD) -> dict[str, Any]:
    """跨候选的横向表 + 块数偏置校验。"""
    rows = []
    for comp in components:
        # 行直接用**打分器的输出**建，不另配一套字段 —— 否则表里少一个 sd、
        # 或者表里的 li 与分数用的 li 又不是同一个数，这种漂移已经出过三次。
        out = score_from_components(comp, {"w_bq": w_bq, "w_ss": w_ss, "w_sd": w_sd})
        rows.append({
            "candidate": out["candidate"],
            "k": out["k"],
            "li": None if math.isnan(comp.li) else out["li"],
            "bq": out["bq"], "ss": out["ss"],
            "sd": out["sd"], "sd_source": out["sd_source"],
            "sd_dup": out["sd_dup"],
            "sd_div": None if math.isnan(comp.sd_div) else out["sd_div"],
            "sd_in_nats": out["sd_in_nats"],
            "delta_scale": out["delta_scale"],
            "delta_scale_source": out["delta_scale_source"],
            "se": out["se"],
            "pen": out["pen"],
            "chunkscore": out["chunkscore"],
            "chunkscore_undefined": out["chunkscore_undefined"],
            # 同 K 才可比：跨 K 用这个数排序会奖励"少切"（实测 m3 事件）
            "k_span": [max(1, out["k"] - 1), out["k"] + 1],
            "li_available": comp.li_available,
            "sv_available": comp.sv_available,
        })
    bias = k_bias(rows)
    # ranking 曾经完全缺失：wiring 从 table["ranking"] 取值，取不到就给 []，
    # 于是 trace 契约里 REQUIRED 的 "ranking" 被一个**空列表**满足了 ——
    # 契约成立、内容为空，是最难发现的那种假通过。
    def _rank(key: str) -> list[str]:
        return [r["candidate"] for r in sorted(
            [r for r in rows if r.get(key) is not None],
            key=lambda r: (-float(r[key]), r["candidate"]))]

    ranking = _rank("chunkscore")
    # **把 SD 项的作用显式暴露出来**：拿掉 SD 后如果排序不变，就说明 SD 在这批候选上
    # 没有提供任何区分信息（或者只贡献了一个公共常数）；如果变了，那"第一名是被 SD
    # 决定的"，必须让读报告的人看见，而不是让他自己做减法去发现。
    sd_ranking = _rank("se")
    return {
        "params": {"w_bq": w_bq, "w_ss": w_ss, "w_sd": w_sd},
        "rows": rows,
        "bias": bias,
        "ranking": ranking,
        "sd_effect": {
            "ranking_without_sd": sd_ranking,
            "top1_changes": bool(sd_ranking) and bool(ranking)
                           and sd_ranking[0] != ranking[0],
            "ranking_identical": sd_ranking == ranking,
            "note": ("ranking_without_sd 是按 SE=BQ+SS 排的序。它等于 ChunkScore 的序，"
                     "说明 SD 项只贡献了一个公共常数；不等则说明第一名是被 SD 项定的，"
                     "而 SD 项本身要先用标签源验过。"),
        },
        "note": ("bias = corr(ChunkScore, K)；设计口径要求 <= -0.5（块越多分越低）。"
                 "只算不判，判定交给门禁层并附 requirements_source。"),
    }


def kendall_tau(pairs: Sequence[tuple[float, float]]) -> float | None:
    """Kendall τ（序数相关），**两个指标只在"排序"意义上有意义时该用它**。

    ChunkScore 是偏好序、不是尺子，所以"它是不是尺寸代理"这个问题本身是序数的：
    分数的排序是否等于按 K 的排序。Pearson corr 假设线性、对离群值敏感，且要求
    分值本身有意义 —— 一个只能排序的量用它来诊断是错配工具。
    """
    n = len(pairs)
    if n < 2:
        return None
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = pairs[i][0] - pairs[j][0]
            b = pairs[i][1] - pairs[j][1]
            if a == 0 or b == 0:
                continue
            if (a > 0) == (b > 0):
                conc += 1
            else:
                disc += 1
    if conc + disc == 0:
        return None
    return round((conc - disc) / (conc + disc), 6)


def k_bias(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """corr(ChunkScore, K)。设计口径要求 <= -0.5（块越多分越低），但这里只算、不判。

    **这是一个退化诊断，不是达标门槛。** 设计文档原文：corr ≤ -0.5 说明分数
    "主要是尺寸代理而非语义边界质量，此时**禁止**用它驱动候选择优"。也就是说
    ≤ -0.5 是**失败信号**，不是达标信号（这一条我先前读反了，据此得出的结论全部作废）。
    正向同样糟糕：偏好碎块。所以判据是**双侧**：|τ|≈0 才说明分数不在数块数。

    在主判据用序数（`tau_vs_k`）而不用 Pearson：ChunkScore 是偏好序、不是尺子，
    用要求"分值本身有意义"的 Pearson 来诊断它是工具错配。
    """
    pts = [(float(r["k"]), float(r["chunkscore"])) for r in rows
           if r.get("chunkscore") is not None]
    if len(pts) < 3:
        return {"corr": None, "n": len(pts),
                "insufficient": True,
                "reason": "需要至少 3 个候选才能算相关系数"}
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((x - mx) * (y - my) for x, y in pts)
    dx = math.sqrt(sum((x - mx) ** 2 for x, _ in pts))
    dy = math.sqrt(sum((y - my) ** 2 for _, y in pts))
    corr = None if dx == 0 or dy == 0 else round(num / (dx * dy), 6)
    # 序数版（主要判据）：排序是否只是按 K 排。|τ|≈1 说明分数就是尺寸代理。
    tau = kendall_tau([(float(r["k"]), float(r["chunkscore"])) for r in rows
                       if r.get("chunkscore") is not None])
    return {"corr": corr, "tau_vs_k": tau, "n": n, "insufficient": corr is None,
            "reason": "" if corr is not None else "某一维方差为 0，corr 无定义"}