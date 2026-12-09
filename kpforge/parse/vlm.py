"""L3 本地 VLM 路线：整页图 -> Markdown。

Two strictly separated operations, because they have different provenance
semantics (this is the "生成内容不得作为锚定来源" invariant):

  page_to_md()      transcription only. Output goes into content_md and may be
                    anchored by downstream source_span. The prompt forbids
                    explanation, summarising and rephrasing.
  describe_figure() understanding/description. Output goes into sidecar with
                    is_generated=True and must NEVER be written into content_md,
                    otherwise downstream would validate model output against
                    model output.
"""

from __future__ import annotations

from typing import Any

from ..core.types import Cost, ToolError, ToolErrorCode, fail

TRANSCRIBE_PROMPT = (
    "你将收到一页文档的图像。请把这一页**逐字转录**为 Markdown。\n"
    "严格要求：\n"
    "1. 只转录，不解释、不总结、不改写、不补全任何原文中没有的内容；\n"
    "2. 保留原有的标题层级（用 # 表示）、列表、编号与段落顺序；\n"
    "3. 表格用 Markdown 表格或 HTML <table> 表示，保留行列对应关系；\n"
    "4. 公式用 LaTeX 表示，包裹在 $...$ 中；\n"
    "5. 图片区域输出占位符 ![图](FIGURE)，不要臆测图的内容；\n"
    "6. 页眉、页脚、页码不要输出；\n"
    "7. 无法辨认的字符用 ▢ 标记，不要猜。\n"
    "只输出 Markdown 正文，不要输出任何解释或代码块围栏。"
)

FIGURE_PROMPT = (
    "你将收到一页文档中的一块图像区域。请客观描述它的内容与作用，"
    "说明它在文档中大致是什么（例如流程图 / 图表 / 截图 / 印章），"
    "以及其中可读的文字或数值。不要推测文档的业务结论。"
    "输出 1-3 句中文。"
)


def page_to_md(client: Any, images: list[bytes], *, endpoint: Any | None = None) -> dict[str, Any]:
    """Transcribe page image(s) into markdown. Returns md + cost + meta."""
    res = client.chat_vision(TRANSCRIBE_PROMPT, images, endpoint=endpoint,
                             max_tokens=4096)
    md = _strip_fences(res.text)
    if not md.strip():
        raise fail(
            code=ToolErrorCode.EMPTY_OUTPUT,
            message="VLM returned empty transcription",
            detail={"chars": 0},
        )
    return {
        "md": md,
        "cost": res.cost,
        "meta": {
            "is_generated": False,
            "model_finish_reason": res.raw.get("finish_reason"),
        },
    }


def describe_figure(client: Any, image: bytes, *, endpoint: Any | None = None) -> dict[str, Any]:
    """Describe a figure region. Caller MUST route this to sidecar only."""
    res = client.chat_vision(FIGURE_PROMPT, [image], endpoint=endpoint, max_tokens=400)
    return {
        "description": res.text.strip(),
        # hard marker: downstream must never treat this as原文
        "is_generated": True,
        "cost": res.cost,
    }


TRANSCRIBE_FIGURE_PROMPT = (
    "你将收到一张文档内嵌图片（可能是流程图 / 结构图 / 截图）。请**只描述图上真实存在的信息**，"
    "按下列结构输出，不要写总结性评论：\n"
    "1. `标题`：图上的标题文字（逐字）；\n"
    "2. `节点/方框`：逐个列出框内文字（逐字），判断框请注明它判断的是什么；\n"
    "3. `连线与条件`：按顺序写出 『A -> B（条件）』 这样的走向，条件取连线或判断框上的标注文字；\n"
    "4. `图例/备注`：图上其它可见文字。\n"
    "看不到或看不清的部分写 `▢`，**不要推测**。若图不是流程图，结构自行调整，"
    "但仍然只写图上真实文字与真实箭头关系。"
)


def transcribe_figure(client: Any, image: bytes, *, endpoint: Any | None = None,
                      max_tokens: int = 1500) -> dict[str, Any]:
    """把图**内部**的信息结构化成文字（节点 / 判断条件 / 走向）。

    与 `describe_figure()` 的区别必须守住：description 是"这张图是什么"的一句话图注，
    transcription 是"图里写了什么"的逐字结构化内容。两者都是**生成内容**，
    都只准进 sidecar（设计文档不变量 2）；真正可以进 `content.md` 的只有
    `page_to_md()` 那种整页逐字转录。
    """
    res = client.chat_vision(TRANSCRIBE_FIGURE_PROMPT, [image],
                             endpoint=endpoint, max_tokens=max_tokens)
    return {
        "transcription": _strip_fences(res.text),
        "is_generated": True,
        "cost": res.cost,
    }


def _strip_fences(text: str) -> str:
    """Models like to wrap output in ```markdown ... ```; strip it."""
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines:
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines.pop()
        t = "\n".join(lines)
    return t.strip()


def estimate_generated_ratio(md: str, sidecar: dict[str, Any]) -> float:
    """Share of delivered characters that came from generation, not transcription."""
    total = len(md) + sum(
        len(str(item.get("description", "")))
        for item in sidecar.get("figures", [])
    )
    if total == 0:
        return 0.0
    gen = sum(len(str(item.get("description", "")))
              for item in sidecar.get("figures", []))
    return round(gen / total, 4)


def attach_figure_description(doc: Any, index: int, description: str, *,
                              model: str | None = None) -> dict[str, Any]:
    """把图区描述写进 `doc.sidecar["images"][index]`，**绝不碰 content_md**。

    这一条是设计文档不变量 2 的落地点：一旦描述进了正文，下游 `source_span`
    精确匹配就变成"用模型输出校验模型输出"，幻觉拦网直接失效。所以这里
    没有"顺便补一句说明到正文"的选项，也不接受调用方传 md。
    """
    entry = {"description": description.strip(), "is_generated": True,
             "description_model": model}
    imgs = doc.sidecar.setdefault("images", [])
    if not imgs:
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message="document has no carved images")
    if not 0 <= index < len(imgs):
        raise fail(code=ToolErrorCode.INVALID_ARGS,
                   message=f"image index {index} out of range ({len(imgs)} images)")
    imgs[index].update(entry)
    return imgs[index]


def describe_doc_images(doc: Any, client: Any, *, endpoint: Any | None = None,
                        limit: int | None = None) -> dict[str, Any]:
    """对 `doc.sidecar["images"]` 里有像素的图逐个调用 L3 VLM 描述。

    只写 sidecar。返回概览（花了多少、跳过多少），方便判断要不要跑。
    """
    images = doc.sidecar.get("images") or []
    done = skipped = 0
    cost = Cost()
    for idx, entry in enumerate(images):
        if limit is not None and done >= limit:
            break
        path = entry.get("path")
        if not path or entry.get("is_generated"):
            skipped += 1
            continue
        with open(path, "rb") as fh:
            blob = fh.read()
        out = describe_figure(client, blob, endpoint=endpoint)
        attach_figure_description(doc, idx, out["description"],
                                  model=str(endpoint) if endpoint else None)
        # 图注只说"这是什么"；图里**写了什么**要单独转录（节点/条件/走向）。
        # 只跑图注会让「1、流程图」这类标题下面永远只有一句泛泛的描述。
        tx = transcribe_figure(client, blob, endpoint=endpoint)
        images[idx]["transcription"] = tx["transcription"]
        images[idx]["transcription_is_generated"] = True
        if isinstance(tx.get("cost"), Cost):
            cost = cost + tx["cost"]
        # `Cost` 是 pydantic 模型，不是 dict：直接 `.get()` 会 AttributeError
        # （实测崩在真调用成功之后 —— 描述已经拿到、却在统计成本时丢掉整次结果）。
        piece = out.get("cost")
        if isinstance(piece, Cost):
            cost = cost + piece
        elif isinstance(piece, dict):
            cost = cost + Cost(**{k: int(v) for k, v in piece.items()
                                  if k in {"prompt_tokens", "completion_tokens",
                                           "calls", "page_count"}})
        done += 1
    return {"described": done, "skipped": skipped,
            "prompt_tokens": cost.prompt_tokens,
            "completion_tokens": cost.completion_tokens,
            "calls": cost.calls}