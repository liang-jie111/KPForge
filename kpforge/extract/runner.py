"""首轮抽取的执行层：拼 prompt → 调模型 → 容错解析 → 过裁判。

和 `kpforge/chunk/view_model.py` 的分工一样：**模型负责生成，规则负责裁决**。
本模块只做"搬字"（prompt 组装/解析/重试），**不做任何质量判断** —— 判断全在
`referee.validate_atoms`，所以错误率不随模型变强或变弱而漂移。

约束（都与 KS 一致，逐字沿用 KS 仓 `src/extractor/prompts/v7/` 的模态模板）：
  * 行号是**块内 1-based**（ES 的 `source_line_spans` 同口径）；
  * `content` 形态由模态模板决定，模板逐字沿用 KS v7（改了就对不上下游解析）；
  * 输出只认 8 个业务模态，其他值一律拒收（`check_content` 里判）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from .modalities import MODALITY_VERSION
from .referee import count_lines

PROMPT_VERSION = "kp_extract.v1"
_PROMPT_PATH = Path(__file__).parent / "prompts" / "kp_extract.v1.txt"

# 抽取走哪个后端。**默认 Bedrock DS 3.2**（与 KS 的 `settings.llm_endpoints` 一致：
# 那边只剩 `deepseek-v32-bedrock`，本地 Qwen 只用于 VLM 图片转录）。
# `KPF_EXTRACT_PROVIDER=text` 切回本地 text 池；此时 `KPF_EXTRACT_ENDPOINT` 指定池名。
EXTRACT_PROVIDER = os.getenv("KPF_EXTRACT_PROVIDER", "bedrock").strip().lower() or "bedrock"
DEFAULT_ENDPOINT = os.getenv("KPF_EXTRACT_ENDPOINT", "text").strip() or "text"


def bedrock_client(ctx: Any, max_tokens: int = 0) -> Any:
    """按 `Config` 里的 view/extract 凭据构造 Bedrock Converse 客户端（每次调用新建）。"""
    from ..llm.bedrock import BedrockConverse

    cfg = getattr(ctx, "config", None) or _default_config()
    return BedrockConverse(
        url=str(getattr(cfg, "view_model_url", "") or ""),
        api_key=str(getattr(cfg, "view_model_key", "") or ""),
        model=str(getattr(cfg, "extract_model", "") or "deepseek.v3.2"),
        proxy=str(getattr(cfg, "view_model_proxy", "") or "") or None,
        max_tokens=int(getattr(cfg, "extract_max_tokens", 8192) or 8192),
        timeout=float(getattr(cfg, "view_model_timeout", 180.0) or 180.0),
        retries=int(getattr(cfg, "view_model_retries", 2) or 2),
    )


def _default_config() -> Any:
    from ..config import DEFAULT_CONFIG

    return DEFAULT_CONFIG


def chat_raw(ctx: Any, system: str, user: str, *, endpoint: str = "",
             max_tokens: int = 8192) -> tuple[str, dict[str, Any]]:
    """一次原始调用（返回 (文本, 成本/元信息)）。抽取与反思共用，避免两处各写一遍后端选择。"""
    backend = provider_of(ctx, endpoint)
    if backend == "bedrock":
        client = bedrock_client(ctx)
        got = client.chat(system=system, user=user, max_tokens=max_tokens)
        usage = got.get("usage") or {}
        return str(got.get("text") or ""), {
            "backend": "bedrock", "model": got.get("model"), "usd": None,
            "prompt_tokens": usage.get("inputTokens") or usage.get("input_tokens"),
            "completion_tokens": usage.get("outputTokens") or usage.get("output_tokens")}
    res = ctx.llm.chat(user, system=system,
                       endpoint=resolve_endpoint(ctx, endpoint or DEFAULT_ENDPOINT),
                       max_tokens=max_tokens)
    return str(res.text), {"backend": "text", "usd": getattr(res.cost, "usd", None),
                           "prompt_tokens": getattr(res.cost, "prompt_tokens", None),
                           "completion_tokens": getattr(res.cost, "completion_tokens", None)}


def provider_of(ctx: Any, endpoint: str = "") -> str:
    """后端选择：显式给了池名（`text`/`vlm`）就走本地；否则按配置（默认 bedrock）。"""
    if str(endpoint or "").strip():
        return "text"
    cfg = getattr(ctx, "config", None)
    return str(getattr(cfg, "extract_provider", "bedrock") or "bedrock").lower()


def resolve_endpoint(ctx: Any, name: str) -> Any:
    """池名 → `Endpoint` 元组（`LLMClient` 只认端点对象，不认名字）。

    名字写错**直接抛**，不要静默退回默认池：那会让"配错了"和"没配"长得一样，
    费用与限流都记到错的端点上去。
    """
    name = str(name or "").strip()
    if not name:
        return None
    cfg = getattr(ctx, "config", None)
    pool = getattr(cfg, f"{name}_pool", None) if cfg is not None else None
    if pool:
        return tuple(pool)
    single = getattr(cfg, name, None) if cfg is not None else None
    if single is not None:
        return (single,)
    raise ValueError(f"未知端点池 {name!r}；可用：text / vlm / embed（见 config.py 的 *_pool）")


def system_prompt(path: str | Path | None = None) -> str:
    return (Path(path) if path else _PROMPT_PATH).read_text(encoding="utf-8")


def render_numbered(text: str, *, start: int = 1) -> str:
    """按 KS 的渲染口径给每行加行号：`N| 原文`（行号从 `start` 起）。"""
    lines = str(text).split("\n")
    width = len(str(start + len(lines) - 1))
    return "\n".join(f"{i + start:>{width}}| {line}"
                     for i, line in enumerate(lines))


def tags_of(chunk: dict[str, Any], kind: str) -> list[str]:
    return [str(t.get("label") or "") for t in (chunk.get("tags") or [])
            if str(t.get("type")) == kind]


def tag_of(chunk: dict[str, Any], kind: str) -> str:
    """单个标签值；没有就空串（**不要用 `tags_of(...)[0]`** —— 没这个标签就 IndexError）。"""
    got = tags_of(chunk, kind)
    return got[0] if got else ""


def build_user_prompt(chunk: dict[str, Any], *, doc_view: dict[str, Any] | None = None) -> str:
    """块级语境 + 带行号的正文。**行号从 1 起（块内相对）**，与 ES 口径一致。"""
    doc = tag_of(chunk, "doc") or str((doc_view or {}).get("title") or "")
    scope, path, block = (tag_of(chunk, "doc_scope"), tag_of(chunk, "path"),
                          tag_of(chunk, "block"))
    ctx_lines = [f"- doc: {doc or '未提供'}"]
    if scope:
        ctx_lines.append(f"- doc_scope: {scope}")
    if path:
        ctx_lines.append(f"- path: {path}")
    if block:
        ctx_lines.append(f"- block: {block}")
    body = render_numbered(str(chunk.get("content") or ""))
    return ("# 块级语境\n" + "\n".join(ctx_lines)
            + f"\n\n# 正文（块内行号，1 起；共 {count_lines(chunk.get('content'))} 行）\n"
            + body + "\n\n按系统提示的模态模板与输出格式，输出 JSON 数组。")


_FENCE = re.compile(r"^\s*(```+|~~~+)\s*(?:json)?\s*$", re.I)
_ARRAY_HINT = re.compile(r"\[\s*\{?")


def parse_atoms(raw: str) -> tuple[list[dict[str, Any]], str]:
    """`parse_atoms_meta` 的二元组包装（老调用方签名不变）。"""
    got = parse_atoms_meta(raw)
    return got["atoms"], got["error"]


def parse_atoms_meta(raw: str) -> dict[str, Any]:
    """容错解析模型的 JSON 数组，返回 `{atoms, error, truncated}`。

    实测过的坏形态（都是真发生过的，不是想象的）：
      * 代码围栏、前后解释文字、单对象而非数组、尾逗号；
      * **字符串里带真实换行**（模型把多行 `table/matrix` content 原样换行写进 JSON，
        严格模式直接报 invalid control character）；
      * **未转义的半角引号**（表单元格里出现 `"诉讼高风险客户"` 这种）；
      * **输出被 max_tokens 截断**（数组没闭合）→ `json_repair` 能补出结构，但补出来的
        是**半条**，所以照旧标 `truncated`，由上层把被截的那条丢掉
        （`output_truncated_last_atom`）：半张表入库比丢了更贵。

    最后一级兜底与 KS 一致 —— KS 的 `_parse_response` 也是 `json.loads` 失败后退到
    `json_repair`。
    """
    text = str(raw or "").strip()
    text = _FENCE.sub("", text) if _FENCE.match(text.split("\n", 1)[0]) else text
    if text.startswith("```"):
        text = re.sub(r"^```+\s*(?:json)?", "", text).replace("```", "").strip()
    truncated_raw = _is_truncated(text)
    start = text.find("[")
    if start < 0:
        start = text.find("{")
        if start < 0:
            return {"atoms": [], "error": "no_json", "truncated": False}
        text = "[" + text[start:] + "]"
    elif start > 0:
        text = text[start:]
    # 只有在**没被截断**时才按最后一个 `]` 裁剪：截断时最后那个 `]` 往往来自被截断
    # 那一条里早就闭合的子数组（`source_lines:[[1,1]]`），裁掉它会把半条也扔掉，
    # 后面就无从"只丢被截那一条"了。
    if not truncated_raw:
        end = text.rfind("]")
        if end >= 0:
            text = text[: end + 1]
    truncated = truncated_raw or _is_truncated(text)
    for candidate in (text, _strip_trailing_commas(text),
                      _fix_newlines(text), _strip_trailing_commas(_fix_newlines(text))):
        for strict in (True, False):        # strict=False = 允许字符串内的裸控制字符
            try:
                data = json.loads(candidate, strict=strict)
            except ValueError:
                continue
            if isinstance(data, dict):
                data = [data]
            if isinstance(data, list):
                return {"atoms": [x for x in data if isinstance(x, dict)],
                        "error": "", "truncated": truncated}

    # 兜底交给 `json_repair`（KS 也是这么做的）：未转义引号、裸换行、截断都能兜住。
    # 但它补出来的是**可能不完整**的结构，所以 `truncated` 必须原样带出去。
    try:
        import json_repair

        repaired = json_repair.loads(text)
    except Exception:                                   # noqa: BLE001 没装这个包就放弃
        repaired = None
    if isinstance(repaired, dict):
        repaired = [repaired]
    if isinstance(repaired, list):
        items = [x for x in repaired if isinstance(x, dict)]
        if items:
            return {"atoms": items, "error": "", "truncated": truncated}
    return {"atoms": [], "error": ("json_truncated" if truncated else "json_unparsable"),
            "truncated": truncated}


def _is_truncated(text: str) -> bool:
    """粗判"被 max_tokens 截断"：**在字符串里结束**，或**括号没闭合**。

    只看"末尾是不是 `]`"会被骗：`table/matrix` 的 content 里本身就带 `[...]`，
    截断点在字符串中间时末尾照样能有个 `]`。
    """
    depth = 0
    in_str = esc = False
    for ch in text:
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
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
    return in_str or depth > 0


def _fix_newlines(text: str) -> str:
    """把**字符串内部**的真实换行/制表符转义。单引号状态机，不动结构字符。"""
    out: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                in_str = False
                out.append(ch)
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                continue
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[\]}])", r"\1", text)


def cache_key(chunk_text: str, *, doc: str, model: str = "") -> str:
    """缓存键：块内容 + 语境 + prompt 版本 + 模态版本 + 模型。

    改 prompt/模态却复用旧缓存 = 拿旧口径的旧结果，所以两个版本号都进键。
    """
    h = hashlib.sha256()
    h.update(str(chunk_text).encode("utf-8"))
    h.update(b"\x00" + str(doc).encode("utf-8"))
    h.update(b"\x00" + PROMPT_VERSION.encode())
    h.update(b"\x00" + MODALITY_VERSION.encode())
    h.update(b"\x00" + str(model).encode())
    return h.hexdigest()


def _cache_read(path: Path | None, key: str) -> str:
    if not path or not path.is_file():
        return ""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("key") == key:
                    return str(rec.get("raw") or "")
    except OSError:
        return ""
    return ""


def _cache_write(path: Path | None, key: str, raw: str) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "raw": raw}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def extract_chunk(ctx: Any, chunk: dict[str, Any], *, doc_view: dict[str, Any] | None = None,
                  endpoint: str = "", max_tokens: int = 6000,
                  cache_path: str | Path | None = None,
                  prompt_path: str | Path | None = None) -> dict[str, Any]:
    """跑一次首轮抽取，返回**已过裁判**的 atoms 与被拒记录（都带原因）。

    签名故意只依赖 `ctx.llm`，不依赖 harness 内部：单块可测、可批量、可换实现。
    """
    from .referee import validate_atoms

    text = str(chunk.get("content") or "")
    chunk_id = str(chunk.get("chunk_id") or f"chunk_{chunk.get('chunk_index', 0)}")
    doc = tag_of(chunk, "doc")
    system = system_prompt(prompt_path)
    prompt = build_user_prompt(chunk, doc_view=doc_view)
    key = cache_key(text, doc=doc)
    cache_file = Path(cache_path) if cache_path else None

    raw = _cache_read(cache_file, key)
    cache_hit = bool(raw)
    cost: dict[str, Any] = {}
    backend = provider_of(ctx, endpoint)
    if not raw:
        raw, cost = chat_raw(ctx, system, prompt, endpoint=endpoint,
                             max_tokens=max_tokens)
        _cache_write(cache_file, key, raw)

    got = parse_atoms_meta(raw)
    atoms, err = got["atoms"], got["error"]
    if err:
        return {"ok": False, "error": err, "raw": raw[:2000], "atoms": [], "dropped": [],
                "cost": cost, "cache_hit": cache_hit, "truncated": got["truncated"],
                "prompt_version": PROMPT_VERSION, "modality_version": MODALITY_VERSION}

    dropped: list[dict[str, Any]] = []
    if got["truncated"] and atoms:
        # 被 max_tokens 截断时，**最后一条**是半条（`json_repair` 会把它补成"看起来完整"
        # 的样子）。宁可丢这一条，也不要把半张表当整表写进 ES。
        cut = atoms.pop()
        dropped.append({"reason": "output_truncated_last_atom",
                        "summary": str(cut.get("summary") or "")[:60],
                        "hint": "提高 max_tokens 或把这一块再切小"})

    kept, rejected = validate_atoms(atoms, text, chunk_id=chunk_id, phase="round1")
    dropped.extend(rejected)
    return {"ok": True, "error": "", "atoms": kept, "dropped": dropped,
            "raw_count": len(atoms), "cost": cost, "cache_hit": cache_hit,
            "backend": backend, "truncated": got["truncated"],
            "prompt_version": PROMPT_VERSION, "modality_version": MODALITY_VERSION}


def extract_document(ctx: Any, chunks: Iterable[dict[str, Any]], *,
                     doc_view: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    """整篇跑一遍（块间串行由调用方决定；这里只保证逐块独立、互不影响）。"""
    out: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for chunk in chunks:
        got = extract_chunk(ctx, chunk, doc_view=doc_view, **kw)
        out.extend(got.get("atoms") or [])
        for item in got.get("dropped") or []:
            dropped.append(dict(item, chunk_id=(chunk.get("chunk_id")
                                                or chunk.get("chunk_index"))))
    return {"ok": True, "atoms": out, "dropped": dropped}