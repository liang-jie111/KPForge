"""OpenAI-compatible client for the local vLLM deployment.

Four call shapes are needed by the design and they are NOT interchangeable:
  * chat(...)            — plain text
  * chat_vision(...)     — page image -> markdown (parsing L3)
  * complete_echo(...)   — `/v1/completions` with echo=True, which is the ONLY way
                           to get logprobs over the *input* tokens (LI needs that;
                           the chat path only returns logprobs of generated tokens)
  * embed(...)           — `/v1/embeddings`, a DIFFERENT service (:8105). The
                           generation endpoint :8400 returns 404 for it, so LI and
                           SD_div cannot be served by the same endpoint.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable

from ..core.types import Cost, ToolError, ToolErrorCode

try:  # pragma: no cover - import guard
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]


class ModelError(Exception):
    def __init__(self, error: ToolError):
        super().__init__(str(error))
        self.error = error


@dataclass
class ChatResult:
    text: str
    cost: Cost
    raw: dict[str, Any]


def _is_connection_error(exc: BaseException | None) -> bool:
    """只把**连接层**失败当作"端点不可达"。

    业务错误（400/校验失败）不该触发熔断 —— 那是请求内容的问题，重试也是错的。
    """
    seen = 0
    while exc is not None and seen < 6:
        name = type(exc).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError",
                    "ConnectTimeout", "ReadError", "ReadTimeout",
                    "RemoteProtocolError", "ConnectionError", "ConnectionResetError"}:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def _is_model_not_found(exc: BaseException | None) -> bool:
    """端点重启后 served id 会变 -> 404 does not exist -> 需要重解 model。"""
    text = str(exc or "").lower()
    return "does not exist" in text or "notfound" in text or "404" in text[:40]


def _encode_image(image: bytes | str) -> str:
    if isinstance(image, str):
        with open(image, "rb") as fh:
            image = fh.read()
    return "data:image/png;base64," + base64.b64encode(image).decode()


class LLMClient:
    """Thin wrapper so tools never touch transport details."""

    def __init__(self, config: Any, *, max_retries: int = 2) -> None:
        if OpenAI is None:  # pragma: no cover
            raise RuntimeError("openai package is required")
        self.config = config
        self.max_retries = max_retries
        self._clients: dict[str, Any] = {}
        # 每个端点一个信号量：**这是唯一真正限制并发的地方**。
        # 之前 config 里有 `concurrency` 字段却没人读，等于没有任何节流 ——
        # 一次打分就能把共享端点灌到 OOM。
        self._sems: dict[str, Any] = {}
        self._sem_lock = threading.Lock()
        # 熔断：连续连接失败后暂时不再撞墙，避免重试+fallback 变成连接风暴
        self._fail_streak: dict[str, int] = {}
        self._dead_until: dict[str, float] = {}
        self._stats_lock = threading.Lock()
        # served id **会随实例重启变化**（实测 :8610 同一个 weight 先后叫
        # Qwen3.5-35B-A3Bb 和 Qwen3.5-35B-A3B），硬编码必然撞 404。
        # 所以按 root 动态解析，短期缓存；撞到 404 就作废缓存重解。
        self._model_cache: dict[str, tuple[str, float]] = {}
        self._model_note: dict[str, str] = {}
        # 池内轮转游标（按池的指纹，而不是按单端点）
        self._rr: dict[tuple[str, ...], int] = {}

    # ------------------------------------------------------------ 节流原语 --
    def _sem(self, endpoint: Any) -> Any:
        key = endpoint.base_url
        with self._sem_lock:
            if key not in self._sems:
                n = max(1, int(getattr(endpoint, "max_concurrency", 1) or 1))
                self._sems[key] = threading.BoundedSemaphore(n)
            return self._sems[key]

    def _acquire(self, endpoint: Any) -> None:
        """等一个槽位。超时**不放行**：拿不到槽位说明端点已经被别人占满，
        再挤进去只会把所有人的请求一起拖垮。"""
        sem = self._sem(endpoint)
        budget = float(getattr(endpoint, "timeout", 60.0)) * 2
        if not sem.acquire(timeout=budget):
            raise ModelError(ToolError(
                code=ToolErrorCode.MODEL_ERROR,
                message=(f"concurrency slot unavailable for {endpoint.base_url} "
                         f"after {budget:.0f}s (max_concurrency="
                         f"{getattr(endpoint, 'max_concurrency', 1)}); refusing to "
                         f"add load to an already saturated endpoint"),
                detail={"endpoint": endpoint.name,
                        "max_concurrency": getattr(endpoint, "max_concurrency", 1)},
                retryable=True,
            ))

    def _release(self, endpoint: Any) -> None:
        try:
            self._sem(endpoint).release()
        except ValueError:                                # pragma: no cover
            pass

    def _admit_prompt(self, endpoint: Any, text: str) -> None:
        """单请求准入。超限 -> 拒绝，不截断。"""
        cap = getattr(endpoint, "max_prompt_tokens", None)
        if not cap:
            return
        from kpforge.chunk.structural import estimate_tokens

        n = estimate_tokens(text)
        if n > cap:
            raise ModelError(ToolError(
                code=ToolErrorCode.UNSUPPORTED,
                message=(f"prompt is ~{n} tokens, over the {cap}-token admission "
                         f"cap for {endpoint.name}; segment the input instead of "
                         f"sending it whole"),
                detail={"endpoint": endpoint.name, "prompt_tokens": n, "cap": cap},
                retryable=False,
            ))

    def _circuit_open(self, endpoint: Any) -> float:
        return max(0.0, self._dead_until.get(endpoint.base_url, 0.0) - time.time())

    def _note_failure(self, endpoint: Any, exc: Exception) -> None:
        if not _is_connection_error(exc):
            return
        with self._stats_lock:
            key = endpoint.base_url
            self._fail_streak[key] = self._fail_streak.get(key, 0) + 1
            threshold = int(getattr(self.config, "llm_circuit_failures", 3) or 3)
            if self._fail_streak[key] >= threshold:
                self._dead_until[key] = time.time() + float(
                    getattr(self.config, "llm_circuit_open_s", 20.0) or 20.0)
                self._fail_streak[key] = 0

    def _note_success(self, endpoint: Any) -> None:
        """成功即闭合熔断。只清计数不清时间窗的话，端点恢复了还要白等满一个窗口。"""
        with self._stats_lock:
            self._fail_streak.pop(endpoint.base_url, None)
            self._dead_until.pop(endpoint.base_url, None)

    # ------------------------------------------------------------ 池化调度 --
    def _pool_for(self, kind: str) -> tuple[Any, ...]:
        pools = {"text": "text_pool", "vlm": "vlm_pool", "embed": "embed_pool"}
        pool = getattr(self.config, pools[kind], None)
        if pool:
            return tuple(pool)
        return (getattr(self.config, kind if kind != "embed" else "embed_endpoint"),)

    def _as_pool(self, endpoint_or_pool: Any, kind: str) -> tuple[Any, ...]:
        if endpoint_or_pool is None:
            return self._pool_for(kind)
        if isinstance(endpoint_or_pool, (list, tuple)):
            return tuple(endpoint_or_pool)
        return (endpoint_or_pool,)

    def _acquire_any(self, pool: tuple[Any, ...],
                     prompt_text: str | None = None) -> Any:
        """从一个池里挑一个**有空槽**的端点并占位。

        先非阻塞试每个成员（池内轮转），全都占满才阻塞等第一个 ——
        阻塞等而不是直接拒绝，是因为并发 3 × 2 端口本来就是给并行用的，
        短暂排队是正常的；但等待有上限，超了就报错而不是无限堆。
        """
        live = [e for e in pool if self._circuit_open(e) == 0]
        if not live:
            soon = min((self._dead_until.get(e.base_url, 0.0) for e in pool),
                       default=0.0)
            raise ModelError(ToolError(
                code=ToolErrorCode.MODEL_ERROR,
                message=(f"every endpoint in the pool is circuit-open "
                         f"({', '.join(e.name for e in pool)}); retry in "
                         f"{max(0.0, soon - time.time()):.0f}s"),
                detail={"pool": [e.name for e in pool]},
                retryable=True,
            ))
        if prompt_text is not None:
            self._admit_prompt(live[0], prompt_text)
        key = tuple(e.base_url for e in live)
        with self._stats_lock:
            start = self._rr.get(key, 0)
            self._rr[key] = start + 1
        for i in range(len(live)):
            ep = live[(start + i) % len(live)]
            if self._sem(ep).acquire(blocking=False):
                return ep
        ep = live[start % len(live)]
        self._acquire(ep)              # 有上限地阻塞等待
        return ep

    @contextmanager
    def _slot_any(self, pool: tuple[Any, ...], prompt_text: str | None = None):
        ep = self._acquire_any(pool, prompt_text)
        try:
            yield ep
        finally:
            self._release(ep)

    @contextmanager
    def _slot(self, endpoint: Any, prompt_text: str | None = None):
        """占一个并发槽位；熔断打开时直接失败，不再往端点撞。"""
        remaining = self._circuit_open(endpoint)
        if remaining > 0:
            raise ModelError(ToolError(
                code=ToolErrorCode.MODEL_ERROR,
                message=(f"circuit open for {endpoint.base_url}: recent connection "
                         f"failures, retry in {remaining:.0f}s (not sending)"),
                detail={"endpoint": endpoint.name, "retry_after_s": round(remaining, 1)},
                retryable=True,
            ))
        if prompt_text is not None:
            self._admit_prompt(endpoint, prompt_text)
        self._acquire(endpoint)
        try:
            yield
        finally:
            self._release(endpoint)

    def _stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {"fail_streak": dict(self._fail_streak),
                    "dead_until": dict(self._dead_until),
                    "models": {k: {"id": v[0], "note": self._model_note.get(k, "")}
                               for k, v in self._model_cache.items()}}

    def _resolve_model(self, endpoint: Any, *, force: bool = False) -> str:
        key = endpoint.base_url
        now = time.time()
        hit = self._model_cache.get(key)
        if hit and not force and hit[1] > now:
            return hit[0]
        want = getattr(endpoint, "expected_root", None) or ""
        chosen, note = endpoint.served_model, "configured"
        try:
            page = self._client(endpoint).models.list()
            rows = [m.model_dump() for m in getattr(page, "data", []) or []]
        except Exception:                                     # noqa: BLE001
            rows = []
        if rows:
            ids = [str(r.get("id")) for r in rows]
            root_match = [r for r in rows
                          if want and want in str(r.get("root") or "")]
            if root_match:
                chosen = str(root_match[0].get("id"))
                note = "resolved_by_root"
            elif endpoint.served_model in ids:
                chosen = endpoint.served_model
                note = "configured_present"
            else:
                chosen = ids[0]
                note = "resolved_first_available"
            if chosen != endpoint.served_model:
                note += f" (configured {endpoint.served_model!r} not usable)"
        with self._stats_lock:
            self._model_note[key] = note
            ttl = float(getattr(self.config, "llm_model_cache_s", 60.0) or 60.0)
            self._model_cache[key] = (chosen, now + ttl)
        return chosen

    def _invalidate_model(self, endpoint: Any) -> None:
        with self._stats_lock:
            self._model_cache.pop(endpoint.base_url, None)

    def _client(self, endpoint: Any) -> Any:
        key = endpoint.base_url
        if key not in self._clients:
            self._clients[key] = OpenAI(
                base_url=f"{endpoint.base_url}/v1",
                api_key=endpoint.api_key,
                timeout=endpoint.timeout,
                max_retries=0,  # we do our own, deterministic retries
            )
        return self._clients[key]

    # ------------------------------------------------------------------ #

    def _post_chat(self, endpoint: Any, messages: list[dict[str, Any]],
                   *, kind: str = "text", **kw: Any) -> ChatResult:
        pool = self._as_pool(endpoint, kind)
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": kw.pop("temperature", self.config.temperature),
            "top_p": kw.pop("top_p", self.config.top_p),
            "max_tokens": kw.pop("max_tokens", 2048),
        }
        # disable the model's own CoT for worker calls: a fixed, low-variance output
        body["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        body.update(kw)

        prompt_text = "\n".join(str(m.get("content") or "") for m in messages
                               if isinstance(m.get("content"), str))
        last: Exception | None = None
        # 外层按池的成员数循环：一个端点重试耗尽就换下一个同权重的端点。
        # 同权重是这个"换"能成立的前提 —— 换权重就是偷换模型。
        attempts_left = max(1, len(pool))
        while attempts_left > 0:
            attempts_left -= 1
            try:
                return self._post_chat_one(pool, body, prompt_text)
            except ModelError as exc:
                last = exc
                if not exc.error.retryable or attempts_left == 0:
                    raise
                continue
        raise ModelError(ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=f"chat failed on every endpoint in the pool: {last}",
            detail={"pool": [e.name for e in pool]},
            retryable=True,
        )) from last

    def _post_chat_one(self, pool: tuple[Any, ...], body: dict[str, Any],
                       prompt_text: str) -> ChatResult:
        last: Exception | None = None
        with self._slot_any(pool, prompt_text) as ep:
            client = self._client(ep)
            for attempt in range(self.max_retries + 1):
                body["model"] = self._resolve_model(ep)
                try:
                    resp = client.chat.completions.create(**body)
                    self._note_success(ep)
                    choice = resp.choices[0]
                    usage = resp.usage
                    cost = Cost(
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                        calls=1,
                    )
                    return ChatResult(
                        text=(choice.message.content or ""),
                        cost=cost,
                        raw={"finish_reason": choice.finish_reason},
                    )
                except Exception as exc:
                    last = exc
                    self._note_failure(ep, exc)
                    if _is_model_not_found(exc):
                        self._invalidate_model(ep)
                    if attempt == self.max_retries:
                        break
                    time.sleep(0.5 * (attempt + 1))
        raise ModelError(ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=f"chat failed on {ep.base_url} after "
                    f"{self.max_retries + 1} attempts: {last}",
            detail={"endpoint": ep.name, "base_url": ep.base_url},
            retryable=True,
        )) from last

    # ------------------------------------------------------------ 对外入口 --
    def chat(self, prompt: str, *, endpoint: Any | None = None,
             system: str | None = None, **kw: Any) -> ChatResult:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._post_chat(endpoint, messages, kind="text", **kw)

    def chat_vision(self, prompt: str, images: Iterable[bytes | str], *,
                    endpoint: Any | None = None, **kw: Any) -> ChatResult:
        pool = self._as_pool(endpoint, "vlm")
        if not pool[0].vision:
            raise ModelError(ToolError(
                code=ToolErrorCode.UNSUPPORTED,
                message=f"endpoint {pool[0].name} is not a multimodal endpoint",
                detail={"base_url": pool[0].base_url,
                        "model": pool[0].served_model},
            ))
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            content.append({"type": "image_url",
                            "image_url": {"url": _encode_image(img)}})
        return self._post_chat(pool, [{"role": "user", "content": content}],
                               kind="vlm", **kw)

    def complete_echo(self, prompt: str, *, endpoint: Any | None = None,
                      **kw: Any) -> dict[str, Any]:
        """Teacher-forced logprobs over the prompt. Needed by the LI term.

        Returns {"tokens": [...], "logprobs": [...], "cost": Cost}.
        """
        pool = self._as_pool(endpoint, "text")
        last: Exception | None = None
        for ep in pool:
            try:
                return self._echo_one(ep, prompt)
            except ModelError as exc:
                last = exc                     # 同权重的下一个端口顶上
                continue
        raise last if isinstance(last, ModelError) else ModelError(ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=f"echo failed on every endpoint in the pool: {last}",
            detail={"pool": [e.name for e in pool]},
            retryable=True,
        ))

    def _echo_one(self, endpoint: Any, prompt: str) -> dict[str, Any]:
        """单端点的 echo。没有重试循环是历史缺口（chat/embed 都有），
        LI 恰好是最容易撞上抖动的那个调用 —— 现在由池 + 熔断兜住。"""
        client = self._client(endpoint)
        with self._slot(endpoint, prompt):
            last: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.completions.create(
                        model=self._resolve_model(endpoint),
                        prompt=prompt,
                        echo=True,
                        logprobs=1,
                        max_tokens=1,
                        temperature=0.0,
                    )
                    self._note_success(endpoint)
                    choice = resp.choices[0]
                    lp = getattr(choice, "logprobs", None)
                    usage = resp.usage
                    cost = Cost(
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=0, calls=1)
                    return {
                        "tokens": getattr(lp, "tokens", []) or [],
                        "logprobs": getattr(lp, "token_logprobs", []) or [],
                        "cost": cost,
                        "endpoint": endpoint.name,
                    }
                except Exception as exc:
                    last = exc
                    self._note_failure(endpoint, exc)
                    if _is_model_not_found(exc):
                        self._invalidate_model(endpoint)
                    if attempt == self.max_retries:
                        break
                    time.sleep(0.5 * (attempt + 1))
        raise ModelError(ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=(f"echo failed on {endpoint.base_url} after "
                     f"{self.max_retries + 1} attempts: {last}"),
            detail={"endpoint": endpoint.name, "base_url": endpoint.base_url},
            retryable=True,
        )) from last

    def logprobs_of(self, prefix_text: str, n_tokens: int, *,
                    endpoint: Any | None = None) -> tuple[list[float] | None, Cost, str]:
        """Teacher-forced logprobs of the LAST `n_tokens` tokens of `prefix_text`.

        Echo semantics matter here: echoing `text[:end]` gives each token's logprob
        conditioned on everything before it in that prompt. So we must send the
        *prefix including the preceding context*, not just the window — otherwise
        the likelihood is computed with no context and LI becomes meaningless.

        Returns (logprobs | None, cost, reason). Never fabricates a value: an
        endpoint without logprob support yields None plus a reason.
        """
        pool = self._as_pool(endpoint, "text")
        if not prefix_text.strip() or n_tokens <= 0:
            return None, Cost(), "empty prefix or n_tokens<=0"

        reasons: list[str] = []
        cost = Cost()
        used: list[str] = []
        for ep in pool:
            try:
                got = self.complete_echo(prefix_text, endpoint=ep)
            except ModelError as exc:
                reasons.append(f"{ep.name}: {exc.error.message}")
                continue
            cost = got.get("cost") or cost
            vals = [v for v in (got.get("logprobs") or [])
                    if isinstance(v, (int, float))]
            if vals:
                used.append(str(got.get("endpoint") or ep.name))
                # 池成员是同一份权重，所以这里**不需要**标"降级"：
                # 换到另一台同权重实例算出来的 Δ 与原来同源。
                return vals[-n_tokens:], cost, ""
            reasons.append(f"{ep.name}: endpoint returned no input-token logprobs")
        return None, cost, "; ".join(reasons) or "no endpoint available"

    def embed(self, texts: Iterable[str], *,
              endpoint: Any | None = None) -> tuple[list[list[float]], Cost]:
        """Embeddings from the dedicated embedding service."""
        pool = self._as_pool(endpoint, "embed")
        ep = pool[0]
        items = [t if t.strip() else " " for t in texts]
        if not items:
            return [], Cost()
        client = self._client(ep)
        last: Exception | None = None
        with self._slot(ep):
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.embeddings.create(
                        model=self._resolve_model(ep), input=items)
                    self._note_success(ep)
                    vectors = [list(d.embedding) for d in resp.data]
                    usage = getattr(resp, "usage", None)
                    cost = Cost(prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                                completion_tokens=0, calls=1)
                    return vectors, cost
                except Exception as exc:
                    last = exc
                    self._note_failure(ep, exc)
                    if _is_model_not_found(exc):
                        self._invalidate_model(ep)
                    if attempt == self.max_retries:
                        break
                    time.sleep(0.5 * (attempt + 1))
        raise ModelError(ToolError(
            code=ToolErrorCode.MODEL_ERROR,
            message=f"embed failed on {ep.base_url}: {last}",
            detail={"endpoint": ep.name, "model": ep.served_model},
            retryable=True,
        ))


def image_from_pdf_page(pdf_path: str, page_index: int, dpi: int = 200) -> bytes:
    """Render one PDF page to PNG bytes (L2/L3 input)."""
    import pymupdf  # local import keeps the dependency optional at import time

    doc = pymupdf.open(pdf_path)
    try:
        page = doc[page_index]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()