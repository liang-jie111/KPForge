"""Endpoint configuration.

IMPORTANT — verified against the live deployment on 2026-*:

    :8400  served id "Qwen3-30B-A3B"      root -> Qwen3.5-35B-A3B      (VLM! accepts images)
    :8000  served id "Qwen3.5-35B-A3Ba"   root -> Qwen3-30B-A3B-Instruct-2507 (TEXT ONLY)
    :8105  served id "Qwen3-Embedding-0.6B"  dim=1024                 (EMBEDDINGS)

能力边界实测（不要混用）：
    :8400  有 logprobs（`/v1/completions` + echo=True，LI 的唯一来源）
           **没有** `/v1/embeddings`（404）
    :8105  只有 embeddings（`/v1/embeddings`）；cos(同句)=1.0，cos(异句)≈0.32

The `id` and the real weights are SWAPPED relative to their names. Never trust the
served id — `llm.probe` reads the `root` field and (optionally) sends one image to
prove multimodality. Getting this wrong makes an OCR step silently return empty
text while the pipeline still reports success.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Endpoint:
    name: str
    base_url: str
    served_model: str          # what to put in the `model` field of the request
    expected_root: str | None = None   # what /v1/models should report as root
    vision: bool = False
    max_model_len: int | None = None
    # ---- 并发上限：**唯一真正生效的节流** ---- #
    # 这个字段以前叫 `concurrency`，但从来没有任何地方读它 —— 纯装饰。后果实测：
    # 一次 5 候选打分向共享端点灌了 ~39 万 prompt token / 72 个请求，端点 OOM。
    # 共享服务上并发默认必须是保守值：单卡 vLLM 并发 1 才是"军规"，
    # 想提高必须是因为知道那台服务的容量，而不是因为想快。
    max_concurrency: int = 1
    # 单请求准入：prompt 估算超过它就是**拒绝**，不是截断。
    # 大文档必须靠分段（c2 的 segment 路径）解决，而不是把整篇塞给端点。
    max_prompt_tokens: int | None = None
    timeout: float = 120.0
    api_key: str = "EMPTY"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")


# 端点清单（这个环境里 id 与 root 会错位，且会变；**判据只看 root**）
#
#  端口   base_url                          served id            root（真实权重）
#  ----   --------------------------------  -------------------  ------------------------
#  8400   http://10.112.2.46:8400           Qwen3-30B-A3B        Qwen3.5-35B-A3B      ← 已下线
#  8610   http://10.112.2.46:8610           Qwen3.5-35B-A3Bb     Qwen3.5-35B-A3B      ← 同权重，现用
#  8900   http://10.112.2.46:8900           Qwen3.5-35B-A3B      ?                    ← 从未连上过
#  8000   http://10.112.2.46:8000           Qwen3.5-35B-A3Ba     Qwen3-30B-A3B-Instruct-2507
#  8105   http://10.112.2.46:8105           Qwen3-Embedding-0.6B Qwen3-Embedding-0.6B
#
# :8400 与 :8610 的 root 完全相同 —— 同一份权重、不同端口，served id 也不一样。
# 所以搬迁端点只改 base_url + served id，**不要改 expected_root**；反过来，
# 拿 id 判断"是不是同一个模型"一定判错（这份部署里 id 和权重是错位的）。
# 这些 LLM 端口会间歇性拒连（实测 :8400/:8610/:8000 都抖过），不是客户端问题。


def _view_model_file_defaults() -> dict:
    """从本仓 `config/llm_endpoints.json` 读 doc_view 端点的默认值。

    导入期求值（和本文件其它 `os.getenv` 一致）。文件缺失/坏掉一律返回 `{}`，
    于是回落到下面的代码默认值 —— 不让"配置没拷到位"变成启动失败。
    """
    try:
        from .llm_config import view_model_settings
        return view_model_settings()
    except Exception:          # noqa: BLE001 —— 配置坏掉不能拖垮 import
        return {}


@dataclass
class Config:
    # --- VLM used by the parsing layer (L3 page -> markdown, figure/table) --- #
    # 池的语义：同一份权重、多个端口。**同权重是这个池能存在的前提** ——
    # 池成员之间可以互换、可以互为故障转移，且 LI 的 logprob 分布同源。
    # 换成不同权重的端口就不是故障转移，而是偷偷换模型。
    vlm: Endpoint = field(default_factory=lambda: Endpoint(
        name="vlm",
        base_url=os.getenv("KPF_VLM_URL", "http://10.112.2.46:8400"),
        served_model=os.getenv("KPF_VLM_MODEL", "Qwen3.5-35B-A3B"),
        expected_root=os.getenv("KPF_VLM_ROOT", "Qwen3.5-35B-A3B"),
        vision=True,
        max_model_len=262144,
        max_concurrency=int(os.getenv("KPF_VLM_CONC", "3")),
        max_prompt_tokens=None,          # 页面图本身很小，由 max_model_len 兜底
        timeout=180.0,
    ))
    vlm_alt: Endpoint = field(default_factory=lambda: Endpoint(
        name="vlm_alt",
        base_url=os.getenv("KPF_VLM_ALT_URL", "http://10.112.2.46:8610"),
        served_model=os.getenv("KPF_VLM_ALT_MODEL", "Qwen3.5-35B-A3B"),
        expected_root=os.getenv("KPF_VLM_ROOT", "Qwen3.5-35B-A3B"),
        vision=True,
        max_model_len=262144,
        max_concurrency=int(os.getenv("KPF_VLM_ALT_CONC", "3")),
        max_prompt_tokens=None,
        timeout=180.0,
    ))

    # --- text model used by chunking / extraction --- #
    text: Endpoint = field(default_factory=lambda: Endpoint(
        name="text",
        base_url=os.getenv("KPF_TEXT_URL", "http://10.112.2.46:8400"),
        served_model=os.getenv("KPF_TEXT_MODEL", "Qwen3.5-35B-A3B"),
        # 这里原本读的是 KPF_VLM_ROOT（复制粘贴残留）：改了 VLM 的期望 root 会
        # 悄悄同时改掉 text 的判据。两个端点现在恰好同值，但那是巧合，不是设计。
        expected_root=os.getenv("KPF_TEXT_ROOT", "Qwen3.5-35B-A3B"),
        vision=False,
        max_model_len=262144,
        max_concurrency=int(os.getenv("KPF_TEXT_CONC", "3")),
        # 准入上限默认关闭（跑在自有 GPU 上，不需要按 token 币制节流）。
        # 留这个字段是为了"整篇塞进去"这类事故还能被一次性关死。
        max_prompt_tokens=int(os.getenv("KPF_TEXT_MAXPROMPT", "0")) or None,
    ))
    text_alt: Endpoint = field(default_factory=lambda: Endpoint(
        name="text_alt",
        base_url=os.getenv("KPF_TEXT_ALT_URL", "http://10.112.2.46:8610"),
        served_model=os.getenv("KPF_TEXT_ALT_MODEL", "Qwen3.5-35B-A3B"),
        expected_root=os.getenv("KPF_TEXT_ROOT", "Qwen3.5-35B-A3B"),
        vision=False,
        max_model_len=262144,
        max_concurrency=int(os.getenv("KPF_TEXT_ALT_CONC", "3")),
        max_prompt_tokens=int(os.getenv("KPF_TEXT_ALT_MAXPROMPT", "0")) or None,
    ))
    # --- a small/cheap endpoint for degradation-chain step 3 (model extract) - #
    # 注意：它**不是** text 池的成员 —— root 不同（Qwen3-30B-A3B-Instruct-2507），
    # 换过去就是换模型，logprob 分布不可比。只用于明确的降级链步骤。
    small: Endpoint = field(default_factory=lambda: Endpoint(
        name="small",
        base_url=os.getenv("KPF_SMALL_URL", "http://10.112.2.46:8000"),
        served_model=os.getenv("KPF_SMALL_MODEL", "Qwen3.5-35B-A3Ba"),
        expected_root=os.getenv("KPF_SMALL_ROOT", "Qwen3-30B-A3B-Instruct-2507"),
        vision=False,
        max_model_len=32768,
        max_concurrency=int(os.getenv("KPF_SMALL_CONC", "1")),
        max_prompt_tokens=int(os.getenv("KPF_SMALL_MAXPROMPT", "0")) or None,
    ))
    # --- embedding service (SD_div only; it is a SEPARATE service from the LLMs) --- #
    embed_endpoint: Endpoint = field(default_factory=lambda: Endpoint(
        name="embed",
        base_url=os.getenv("KPF_EMBED_URL", "http://10.112.2.46:8105"),
        served_model=os.getenv("KPF_EMBED_MODEL", "Qwen3-Embedding-0.6B"),
        expected_root=os.getenv("KPF_EMBED_ROOT",
                                "Qwen3-Embedding-0.6B"),
        vision=False,
        # 服务端实测上下文 4096（/v1/models 里写的就是这个数）；写 8192 会让
        # 超长块直接撞 400，而不是被截断后正常出结果。
        max_model_len=int(os.getenv("KPF_EMBED_MAXLEN", "4096")),
        # 嵌入是独立的小服务、单条请求很轻，但仍然是共享的 -> 保守给 4，不是 10
        max_concurrency=int(os.getenv("KPF_EMBED_CONC", "4")),
        max_prompt_tokens=int(os.getenv("KPF_EMBED_MAXPROMPT", "4000")) or None,
        timeout=60.0,
    ))
    embedding_dim: int = int(os.getenv("KPF_EMBED_DIM", "1024"))

    # --- sampling: fixed low temperature, never raised for "diversity" --- #
    temperature: float = 0.0
    top_p: float = 0.1

    # --- parsing layer knobs --- #
    llm_c2max_tokens: int = 30_000     # above this c2 switches to outline_guided
    min_unit_coverage: float = 0.95
    min_parse_chars: int = 32
    vlm_dpi: int = 200
    vlm_max_pages_per_call: int = 1

    # --- chunking knobs --- #
    # T_max 的**唯一事实来源**。三个地方曾经各写一份：
    #   freeze --token-limits 默认值 / select-partition --doc 的硬编码元组 /
    #   _scratch 批量脚本的 TOKEN_LIMITS —— 改一处忘两处是必然的（已经发生过）。
    # 现在全部从这里读；`tests/test_chunk_tiers.py` 守住"不许再各写一份"。
    # 单档：不再扫 200/400/700/1200/2000 五个档位。实测 700→4000 全语料 K 只从 38
    # 降到 34（−11%）——因为 K 由**章节结构 + 原子大表**决定，不由预算决定，
    # 多档扫描买到的东西约等于 0，却让候选数 ×5、冻结键全部带档位。
    # 3000 而不是 4000：K 相同（34），但给抽取 prompt 留更多余量。
    # --- 标题推断的两把开关（灰度用） --- #
    # A1 `first_para_guard`：doc2md 默认把**首段恒当文档标题**（`# …`）。老文档常常
    #    把 `一、适用团队` 这种节标题写在首段，于是它被吃成标题、后面的 `二、`…`七、`
    #    全成了"编号孤儿"，结构审计判不可信、被迫走模型切分。
    #    True = 首段长得像编号节标题（且后文有同族兄弟）时，**不**把它当标题。
    # A2 `cn_chain`：编号链兜底（`classify_numbered_chains`）原先只认 `1、` 阿拉伯族。
    #    True = 同时认 `一、`/`二、` 中文族（判据不变：整链 ≤20 字、不带句读、链长 ≥2）。
    # 两个都只在"样式标题不可用"（`style_headings <= 1`）时才起作用。
    # 默认值由环境变量控制，便于按实例灰度：`KPF_HEADING_FIRST_GUARD` / `KPF_HEADING_CN_CHAIN`。
    # **灰度已通过，默认开**。回退：`KPF_HEADING_FIRST_GUARD=0` / `KPF_HEADING_CN_CHAIN=0`
    # （进程级开关，按实例灰度就是按实例设环境变量）。
    heading_first_para_guard: bool = os.getenv(
        "KPF_HEADING_FIRST_GUARD", "1").strip().lower() in {"1", "true", "yes", "on"}
    heading_cn_chain: bool = os.getenv(
        "KPF_HEADING_CN_CHAIN", "1").strip().lower() in {"1", "true", "yes", "on"}

    # --- doc_view 语义视图（P0：模型产出，规则校验） --- #
    # 默认**关**：这是一次真实的模型调用/文档（AWS Bedrock DeepSeek 3.2），开着就是花钱。
    # 灰度按实例设 `KPF_DOC_VIEW_MODEL=1`；关掉时行为与 v3（纯规则、0 调用）完全一致。
    doc_view_model: bool = os.getenv(
        "KPF_DOC_VIEW_MODEL", "0").strip().lower() in {"1", "true", "yes", "on"}
    # 端点默认值来源：**KPForge 自己的 `config/llm_endpoints.json`**，不再跨项目读
    # KS 的 `settings.llm_endpoints`（换路径/改类名就会断，还得靠 PYTHONPATH 注入）。
    # 优先级：环境变量 > 本仓配置文件 > 下面的代码默认值。
    _view_ep = _view_model_file_defaults()
    view_model_url: str = os.getenv(
        "KPF_VIEW_MODEL_URL",
        _view_ep.get("url")
        or "https://bedrock-runtime.us-west-2.amazonaws.com/model/deepseek.v3.2/converse")
    view_model_name: str = os.getenv(
        "KPF_VIEW_MODEL_NAME", _view_ep.get("name") or "deepseek.v3.2")
    # key 默认从 `config/llm_endpoints.json` 取（文件自己 gitignore、权限 600）；
    # 环境变量仍可覆盖，`kpforge_serve_v5.sh --doc-view-key` 就是走这条路。
    view_model_key: str = os.getenv("KPF_VIEW_MODEL_KEY", _view_ep.get("key") or "")
    # 本机出网必须过这个代理：httpx 走得通，urllib/requests 会被代理 418 掐掉
    view_model_proxy: str = os.getenv(
        "KPF_VIEW_MODEL_PROXY", _view_ep.get("proxy") or "http://10.193.204.1:8080")
    view_model_max_tokens: int = int(os.getenv("KPF_VIEW_MODEL_MAX_TOKENS", "8192"))
    view_model_timeout: float = float(
        os.getenv("KPF_VIEW_MODEL_TIMEOUT", str(_view_ep.get("timeout") or 300)))
    # --- 抽取端点 --- #
    # KS 的 `settings.llm_endpoints` 只剩 `deepseek-v32-bedrock`（本地 Qwen 那几个已注释掉），
    # 所以**抽取与视图都走 Bedrock DS 3.2**；本地 Qwen 只在 VLM 图片转录时用。
    # `KPF_EXTRACT_PROVIDER=text` 可切回本地 text 池（离线/对照实验/额度吃紧时用）。
    extract_provider: str = os.getenv("KPF_EXTRACT_PROVIDER", "bedrock").strip().lower()
    extract_model: str = os.getenv("KPF_EXTRACT_MODEL", "").strip() or view_model_name
    extract_max_tokens: int = int(os.getenv("KPF_EXTRACT_MAX_TOKENS", "8192"))

    # 视图按内容 sha 缓存复用；(空 = 不落盘)
    view_model_cache: str = os.getenv("KPF_VIEW_MODEL_CACHE", "")
    # 投喂方式：full=把**全文逐行**丢给模型（默认，指代消解/召回都要全文）
    #           skeleton=老做法（只给大纲+每节首几行，省 token 但看不到指代对象）
    view_model_mode: str = os.getenv("KPF_VIEW_MODEL_MODE", "full").strip().lower()
    # 单次投喂的字符上限。默认**160k 字符 ≈ 91k token**，绝大多数业务文档一次就能看全
    # （模型实测上限 163,840 tokens（输入+输出）、中文约 1.75 字符/token）。
    view_model_max_input: int = int(os.getenv("KPF_VIEW_MODEL_MAX_INPUT", "160000"))
    # 绝对安全线：超过它就不能再加大单批（给 system/user 模板与输出留余量）
    view_model_hard_input: int = int(os.getenv("KPF_VIEW_MODEL_HARD_INPUT", "250000"))
    # 最多切几段。**切几段由文档大小决定，而不是固定批大小**：
    # 批数不够时自动把每批放大（见 `plan_batches`），保证"每次尽量看全"。
    view_model_max_batches: int = int(os.getenv("KPF_VIEW_MODEL_MAX_BATCHES", "8"))
    # 代理 502/504/断连的退避重试次数（仍失败则 全文→骨架→规则 逐级降级）
    view_model_retries: int = int(os.getenv("KPF_VIEW_MODEL_RETRIES", "2"))
    # 是否让模型输出节级 `gist`（一句话摘要）。**默认关**：下游抽取/检索都不消费它，
    # 块正文里本来就有这些内容，生成它等于白烧输出 token（实测约占输出 10–15%）。
    # 关掉时块头的【本块讲什么】回退到"标题去编号"，tags 里也不再出现 `gist`。
    view_gist: str = os.getenv("KPF_VIEW_GIST", "0")

    # 整个 doc_view 模型阶段的**总时间预算**（秒）。单次超时×重试×批数可能叠到几十分钟，
    # 这里给一个硬预算：用尽就带着已完成的部分收工，不再重试/不再开新批。
    # 调用方（KS）的 HTTP 超时要大于它，见 integration README。
    view_model_deadline: float = float(os.getenv("KPF_VIEW_MODEL_DEADLINE", "420"))

    chunk_token_limits: tuple[int, ...] = (3000,)   # c1 档位（单档）
    chunk_model_token_limit: int = 3000             # c2/c3 的 T_max
    chunk_token_limit: int = 3000      # 兜底 T_max（run 与工具层省略参数时用）
    k_cap_factor: int = 2

    # --- LI / logprob knobs --- #
    # 每次 echo 的上下文上界。真实上下文的长度直接决定成本（每个候选要 K 次前向），
    # 所以这里显式封顶，并把「条件于多长上下文」写进分量里，而不是假装是全前缀。
    li_context_tokens: int = 512

    # 这里曾经有一个 `li_fallback_endpoint`（指向 :8000）。已删除：
    # :8000 的 root 是 Qwen3-30B-A3B-Instruct-2507，跟 text 池的
    # Qwen3.5-35B-A3B **不是同一个模型**，拿它的 logprob 算 LI 等于换了分布，
    # 而这个差别此前只靠一个 "FALLBACK:" 前缀在文本里提示 —— 太容易被忽略。
    # 故障转移现在由 text_pool 内部完成：同一份权重、不同端口，分布同源。

    # --- 端点保护的共享旋钮 --- #
    # 连续 N 次**连接层**失败 -> 熔断 X 秒。业务错误(400)不触发。
    # 没有熔断时，重试(3次) + fallback(3次) × 72 条边界 = 432 次连接尝试，
    # 端点越不稳，我们撞得越狠。
    llm_circuit_failures: int = int(os.getenv("KPF_CIRCUIT_FAILURES", "3"))
    llm_circuit_open_s: float = float(os.getenv("KPF_CIRCUIT_OPEN_S", "20"))
    # served id 变动的容忍窗口：这段时间内不再重复查 /v1/models
    llm_model_cache_s: float = float(os.getenv("KPF_MODEL_CACHE_S", "60"))
    # LI 固定端点（端点名）。设计文档要求"不得走 LLMPool 轮询"，因为 logprob
    # 跨部署不可比、会毁掉跨文档可比性。这里留显式旋钮而不是隐式取第一个。
    li_pin: str = os.getenv("KPF_LI_PIN", "text")
    # LI 两级归一化的尺度参数（文档初值 0.5）：li_i = exp(-max(0,Δ)/tau_delta)。
    # 它是**报告口径**的参数，不再决定分数骨架（分数是 τ-free 的幅度版）。
    tau_delta: float = float(os.getenv("KPF_TAU_DELTA", "0.5"))
    delta_mode: str = os.getenv("KPF_DELTA_MODE", "increment")
    # LI 打分的并行度。默认 = 池内各端点的并发上限之和，这样线程数**由端点的
    # 容量决定**，而不是拍一个"看起来快"的数字 —— 否则就是自己造一个新的过载源。
    li_max_workers: int = int(os.getenv("KPF_LI_WORKERS", "0"))    # 0 = 自动

    # --- 端点池 --- #
    # 每个池成员各自限并发（信号量按 base_url 建，所以 text 和 vlm 打同一个端口
    # 时共用同一个额度，不会出现 3+3=6 的漏洞）。
    @property
    def text_pool(self) -> tuple[Endpoint, ...]:
        return (self.text, self.text_alt)

    @property
    def text_capacity(self) -> int:
        """text 池同一时刻能容纳的请求数（按端口去重后求和）。"""
        seen: dict[str, int] = {}
        for ep in self.text_pool:
            seen[ep.base_url] = max(seen.get(ep.base_url, 0), ep.max_concurrency)
        return sum(seen.values()) or 1

    @property
    def vlm_pool(self) -> tuple[Endpoint, ...]:
        return (self.vlm, self.vlm_alt)

    @property
    def embed_pool(self) -> tuple[Endpoint, ...]:
        return (self.embed_endpoint,)

    def endpoint(self, name: str) -> Endpoint:
        try:
            return getattr(self, name)  # type: ignore[no-any-return]
        except AttributeError as exc:
            raise KeyError(f"unknown endpoint: {name}") from exc


DEFAULT_CONFIG = Config()