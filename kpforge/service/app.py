"""切分服务的 HTTP 门面（FastAPI）。

一个入口两种形态：

    POST /v1/chunk   multipart/form-data   file=<字节>  & filename=<名>   → 多源文档：解析 + 切
    POST /v1/chunk   application/json      {"raw_text": "...", "filename": "x.md"} → raw：建块 + 切

其余参数两种形态同名同义（见 `DEFAULTS`）。响应形状见 `chunker.chunk_request`。

为什么是 sidecar 而不是让调用方 `import kpforge`：解析层依赖重（PyMuPDF 等）、
端点配置（`KPF_TEXT_URL` 一族）和调用方的 LLM 池是两套、崩一个不该带走另一个。
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .chunker import (ALL_SUFFIXES, ROUTES, WANTS, ServiceError, chunk_request,
                      MEDIA_ROOT)

MAX_BYTES = int(os.getenv("KPF_SERVICE_MAX_BYTES", str(96 * 1024 * 1024)))
MAX_CONC = int(os.getenv("KPF_SERVICE_CONC", "2"))

DEFAULTS: dict[str, Any] = {
    "token_limit": 3000,
    "route": "auto",
    "floor": 30,
    "floor_ratio": 0.25,
    "k_target": 1,
    "pseudo_headings": True,
    "image_text": True,          # 多源文档解析默认开（图片/流程图节点要进正文）
    "with_context": True,        # 语境化零调用，默认开
    "want": "chunks",
    # content 给哪一版：**只有 raw（原文逐字）**；annotated 是兼容别名（等价 raw）
    "content_mode": "raw",
    # 解析后的 MD：切点与行号都相对它，溯源展示要的就是它（docx/doc/pdf 无法直接高亮）
    "include_md": True,
    "include_line_offsets": False,
    "probe": False,              # 跨候选排序才需要；开了会真跑 ChunkScore + 探针
    "probe_repeats": 2,
    "project_id": "kpforge-service",
    "doc_id": None,
    # **标题提示**：上游知道"原始文件名/文档名"时传它。KS 落盘时会把上传文件改名成
    # `doc_<id>.docx`，只按文件名派生就只剩哈希名 —— 版本口径（`（一线版）`）也跟着丢。
    # 顺序：正文标题（模型验证通过）→ doc_title → 文件名派生 → 原文件名。
    "doc_title": "",
}

_SEM: asyncio.Semaphore | None = None


def _sem() -> asyncio.Semaphore:
    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(MAX_CONC)
    return _SEM


app = FastAPI(title="KPForge 切分服务", version="0.1.0",
              description="多源文档解析 + 结构切分（同一个入口，raw 跳过格式解析）")


# --------------------------------------------------------------------------- #
# 参数归一（form 里的值全是字符串）
# --------------------------------------------------------------------------- #


def _coerce(name: str, value: Any) -> Any:
    if value is None or value == "":
        return DEFAULTS.get(name)
    if isinstance(value, bool):
        return value
    target = type(DEFAULTS.get(name))
    if target is bool:
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ServiceError(f"参数 {name} 需要布尔值，收到 {value!r}",
                               status=400, code="bad_param")
        return bool(value)
    if target is int:
        return int(value)
    if target is float:
        return float(value)
    return str(value)


def _knobs(raw: dict[str, Any]) -> dict[str, Any]:
    """只取白名单里的参数：未知键直接忽略（不把上游的任意字段带进内核）。"""
    out: dict[str, Any] = {}
    for key in DEFAULTS:
        if key in raw:
            out[key] = None if key == "doc_id" and not raw[key] else _coerce(key, raw[key])
    return out


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {"ok": True, "service": "kpforge-chunk", "version": app.version,
            "max_bytes": MAX_BYTES, "max_concurrency": MAX_CONC}


@app.get("/v1/capabilities")
async def capabilities() -> dict[str, Any]:
    return {
        "endpoint": "POST /v1/chunk",
        "inputs": ["multipart/form-data: file + filename",
                   "application/json: {raw_text, filename}"],
        "suffixes": {"document": sorted(ALL_SUFFIXES),
                     "raw": [".md", ".markdown", ".txt"]},
        "routes": {"auto": "结构可信只跑 c1；否则真跑 c2/c3",
                   "all": "总是三路",
                   "c1": "只跑 c1"},
        "wants": {"chunks": "带来源与行号的块", "rows": "ES doc_chunks 形状的行",
                  "resolved": "语境化后的完整分区"},
        "doc_view": {
            "switch": "KPF_DOC_VIEW_MODEL（进程级，默认 0=纯规则零调用）",
            "model": "AWS Bedrock DeepSeek 3.2（Converse，经公司代理）",
            "calls": "1 次/文档（全文按章节分批，最多 4 批）；命中内容 sha 缓存则 0 次",
            "feed": "**解析后全文逐行**（`L<n>|` 前缀即行号）整篇丢给模型，让它通读直出",
            "budget": "模型阶段总预算 `KPF_VIEW_MODEL_DEADLINE`（默认 420 s）；用尽带部分结果收工，"
                      "再不行退回规则视图 —— 同步调用方超时须大于此值",
            "what": "模型产出语义（标题/文档角色/谁执行管谁/系统/外部文档/术语/每节 gist+role），"
                    "规则只校验'引用是否逐字存在'，引不到就丢（`parse_meta.doc_view.verification`）",
            "untouched": "切点、K、行号、门禁一律不受影响（视图只进 chunks[].tags）",
            "gist": "节级摘要默认关闭（`KPF_VIEW_GIST=0`）：下游不消费、正文里已有",
            "tags": "chunks[].tags 按 `kp_ctx v5` 词表填充：kp_ctx/doc(文档标题，恒有)/doc_scope(适用范围，恒有)/path/block(本块小标题或表名)/deictic/kp（**没有 ref**：书名在同块正文里逐字可见，引用关系交下游模态；**没有 role**：块级文体标签会带偏知识点模态判断）"
                    "（gist 默认关）—— **块级语境只走 tags**，不再有块头文本",
        },
        "content_modes": {
            "raw": "原文逐字（= chunks[].text），**唯一形态**；默认",
            "annotated": "**已下线别名**（等价 raw）：内联补注不再生成",
            "extract": "**已下线**（400 `head_retired`）：块头里的东西 tags 全都有，"
                       "人读版块头只剩离线交付件（`_ctx/*.md`）",
        },
        "block_head": {
            "status": "已下线（`content_mode=extract` 返回 400 head_retired）",
            "why": "块头内容 ⇔ tags：doc/path/doc_scope/block/role/deictic；"
                   "引用关系不靠正文插注（补注已下线），由下游引用型知识模态承载",
            "still_here": "`chunks[].content_head_lines` 保留字段但恒为 0；离线交付件仍渲染块头供人读",
        },
        "defaults": DEFAULTS,
        "max_bytes": MAX_BYTES,
        "media_root": MEDIA_ROOT,
        "md": {"when": "include_md=true（默认）", "fields":
               ["content", "sha256", "chars", "lines", "source", "generated_spans",
                "line_offsets(可选)"],
               "why": "chunks[].line_start/line_end 都是相对这份 MD 的行号；"
                      "docx/doc/pdf 原文件无法按行高亮，溯源展示要用 MD"},
        "notes": [
            "raw 只跳过文档格式解析，仍然建块（c1 需要块表）",
            "image_text 默认开：图片/流程图会经 VLM 转录注入正文",
            "with_context 默认开且零模型调用：块自带面包屑与背景块",
        ],
    }


@app.post("/v1/chunk")
async def chunk(request: Request) -> JSONResponse:
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    try:
        raw: dict[str, Any] = {}
        data: bytes | None = None
        raw_text: str | None = None
        if ctype == "multipart/form-data":
            form = await request.form()
            uploads = [u for u in form.getlist("file")
                       if hasattr(u, "read")] if hasattr(form, "getlist") else []
            if not uploads:
                raise ServiceError("multipart 形态必须带 file 字段", status=400,
                                   code="no_file")
            if len(uploads) > 1:
                # 契约是**一次单文件**：静默只取第一个会让上游以为都处理了
                raise ServiceError(
                    f"一次只接受一个文件，收到 {len(uploads)} 个；"
                    "多文件请并发调本接口", status=400, code="multiple_files")
            upload = uploads[0]
            data = await upload.read()
            if len(data) > MAX_BYTES:
                raise ServiceError(f"文件过大（{len(data)} > {MAX_BYTES} 字节）",
                                   status=413, code="too_large")
            if not data:
                raise ServiceError("文件为空", status=400, code="empty_file")
            raw = {k: v for k, v in form.items() if k != "file"}
            raw.setdefault("filename", str(getattr(upload, "filename", "") or ""))
            if not str(raw.get("filename") or "").strip():
                raise ServiceError("filename 缺失：后缀决定解析路线，不能用匿名文件",
                                   status=422, code="missing_suffix")
        elif ctype == "application/json":
            body = await request.json()
            if not isinstance(body, dict):
                raise ServiceError("JSON 形态需要一个对象", status=400, code="bad_json")
            raw = dict(body)
            raw_text = body.get("raw_text")
            if raw_text is None:
                raise ServiceError("JSON 形态需要 raw_text（文档请用 multipart 传 file）",
                                   status=400, code="no_input")
            if not str(raw.get("filename") or "").strip():
                raise ServiceError("filename 缺失：后缀决定解析路线（raw 只收 .md/.txt）",
                                   status=422, code="missing_suffix")
            if len(str(raw_text).encode("utf-8")) > MAX_BYTES:
                raise ServiceError("raw_text 过大", status=413, code="too_large")
        else:
            raise ServiceError(f"不支持的 Content-Type: {ctype or '(空)'}；"
                               "用 multipart/form-data 传 file，或 application/json 传 raw_text",
                               status=415, code="bad_content_type")

        knobs = _knobs(raw)
        filename = str(raw.get("filename") or "").strip()
        async with _sem():
            result = await asyncio.to_thread(
                chunk_request, filename=filename, data=data, raw_text=raw_text,
                **knobs)
        return JSONResponse(result)
    except ServiceError as exc:
        return JSONResponse({"ok": False, "error": exc.to_dict()},
                            status_code=exc.status)
    except Exception as exc:                      # noqa: BLE001
        return JSONResponse(
            {"ok": False,
             "error": {"code": "internal", "message": f"{type(exc).__name__}: {exc}"}},
            status_code=500)


@app.exception_handler(json.JSONDecodeError)
async def _bad_json(_request: Request, exc: json.JSONDecodeError) -> JSONResponse:
    return JSONResponse({"ok": False,
                         "error": {"code": "bad_json", "message": str(exc)}},
                        status_code=400)