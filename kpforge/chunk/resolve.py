"""块级「语境化」：让每个块自己读得懂自己。

**位置**：`原始切分（多候选择优） → 语境化（每块一次） → resolved 分区 → 下游抽取只读它`。

**这一版的口径（用户定，替代上一版）**

块真正缺的不是"实体清单"，是四件事：

1. **这块讲什么** —— 所属章节 + 节内小标题。`2、执行/判断标准（20250528更）` 是**段落**
   不是标题，会被切到上一块，于是表格块开头就是 `| 流程节点 | 执行/判断标准 |`；
   补上"这是《客户协商减免处理流程》的执行/判断标准"，知识完整性就成立了。
2. **这条规则对谁生效** —— 团队 / 产品 / 系统范围。这决定知识点能不能落地。
3. **这块长什么样** —— 表格 5 行 × 2 列、每行一条规则；不拆表、只描述结构。
4. **哪些内容不在这份文档里** —— `参考《减免办理说明（二线版）》` 意味着规则在别处，
   不标出来下游会当作已经完整。
5. **我在哪一组并列项的第几条** —— 只在"这一组被切开"时出现
   （`【本块位置】本节并列项第 3–6 条（共 8 条；前 2 条在上一块）`）。切分层能保住放得进
   T_max 的整组，放不进去时必须切 —— 那时块首就是 `3、先还款后减免的方案…`，不告诉它
   位置，它就不知道这是谁的第 3 条。

**不做**（上一版的错误）：把全文专名抽成清单塞进每块（`系统：ICRM、outer库、核身验证码…`
——块根本不知道该用哪个），以及消解 `该合同`/`此方案` 这类**现场指代**（它们不影响知识
完整性：从"若该合同历史有减免记录，需升级"直接就能推出规则）。

**仍保留就地标注**（`原词（注：…）`，不删原文），但只用于两类**真的影响理解**的引用：
**不再往正文里插注**（曾经会补 `《X》（内容不在本文档）`、`5809（产品名）` 两类，
已于 2026-11-27 下线：引用关系改由下游的引用型知识模态承载，正文保持原文逐字）。
"""

from __future__ import annotations

import re
from typing import Any

from ..parse.base import ParsedDocument
from . import need as need_mod
from .context import (_PROD_CODE, caption_for, crumbs_at, references_in,
                      section_at, section_owning)
from .structural import Partition, _item_number, _numbered_runs, structural_units

RESOLVE_SCHEMA_VERSION = "chunk_ctx.v3"

_PRECEDING_CHARS = 120
_CAPTION_MAX = 60          # 超过这个长度就不是"小标题"，是正文

# 现场指代：**不解析**，只计数留痕（证明是有意放过，不是没想到）
_DEICTIC = re.compile(
    r"(?:该|此|上述|前述)(?:合同|产品|客户|工单|节点|方案|流程|制度|文档|标准|"
    r"权限|话术|价格|费项|标签|表|图|条|款|项|步|金额|期限|记录|政策|指引|说明)")
_DOC_REF_INLINE = re.compile(r"《(?P<title>[^》\n]{2,40})》")


def _preceding_line(text: str, pos: int) -> tuple[list[int] | None, str]:
    """本块起点之前、**像小标题的那一行**（返回 `(span, 跳过原因)`）。

    不能无脑取"上一行"：实测表格块的上一条"行"是 `| 提交豁免 | 提交豁免任务需注意：…`
    整整一格内容，塞进背景块只是噪音，还会把 `<br>` 一起带进来。
    """
    j = pos
    while j > 0:
        a = text.rfind("\n", 0, j - 1) + 1
        raw = text[a:j]
        line = raw.strip()
        if line:
            if line.startswith("#"):
                return None, "heading_handled_by_crumbs"
            if line.startswith("|"):
                return None, "previous_line_is_table_row"
            if len(line) > _CAPTION_MAX:
                return None, "previous_line_too_long"
            lead = len(raw) - len(raw.lstrip())
            return [a + lead, a + lead + len(line)], ""
        if a == 0:
            return None, "no_previous_line"
        j = a - 1
    return None, "no_previous_line"


_WS = re.compile(r"\s+")


def _squash_text(x: str) -> str:
    """去掉所有空白再比 —— 标题里常有全角空格/换行，直接 `in` 会误判成"正文没有"。"""
    return _WS.sub("", str(x or ""))


_FIRST_LINE_LABEL = re.compile(
    r"^\s*(?:[0-9０-９]{1,2}\s*[、.．]|[（(][0-9０-９一二三四五六七八九十]{1,2}[）)])\s*\S")


def _first_line_label(text: str, *, limit: int = 80) -> str:
    """块首行如果是编号小标题，它就是这块的名字。

    比"在视图里查最近的小标题"更可靠：这份文档里的标签常常**很长**
    （`3、与借款人协商减免前，满足以下任一场景，需补充"核身验证码"验证通过…`），
    视图按"短小标题"口径收不进来，但块自己就带着它。
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= limit and _FIRST_LINE_LABEL.match(stripped) \
                and not stripped.endswith("。"):
            return re.sub(r"\s+", " ", stripped)
        return ""
    return ""


def _subject_line(section: dict[str, Any] | None,
                  caption: dict[str, Any] | None) -> str:
    """块的主旨串 —— **只作为数据字段返回，不再写进块头**。

    「本块讲什么」那行已删除：规则版等于"标题去编号"，和【章节】重复；模型版是 gist，
    下游不消费（`KPF_VIEW_GIST` 默认已关）。这里保留计算是因为
    `contextualize_chunk()["subject"]` 还被统计/报告用着。
    """
    if not section:
        return ""
    gist = str(section.get("gist") or "").strip()
    base = gist or section.get("subject") or section.get("text") or ""
    if caption:
        base = f"{base} › {caption['text']}"
    return base


_SCOPE_ITEM_MAX = 6


def _scope_line(section: dict[str, Any] | None, view: dict[str, Any]) -> str:
    """**只写本节自己的范围**，不再回灌文档级实体清单。

    之前的做法是"本节没写范围 → 抄一份 doc_scope 进来"，于是 7 个块里有 6 个带着
    一字不差的一长串产品名/系统名（`滴水贷（4301）、小鹅花钱存量导流（5809）…`）。
    这正是用户说的"孤零零的实体"：它和这一块讲的规则没有关系，只是**文档级的属性**。
    文档级范围属于文档（见 `doc_view.doc_scope`，知识点挂钩时再用），块头只声明
    "本节有没有额外限定"。
    """
    scope = {k: list((section or {}).get(k) or [])
             for k in ("teams", "products", "systems")}
    if not any(scope.values()):
        # 本节没有**声明**范围 → 不说话。文档级范围是文档的属性（`doc_view.doc_scope`），
        # 每个块都抄一遍只会制造 6/7 一字不差的重复行。
        return ""
    parts = []
    for key, label in (("teams", "团队"), ("products", "产品"), ("systems", "系统")):
        vals = scope.get(key) or []
        if not vals:
            continue
        shown = "、".join(vals[:_SCOPE_ITEM_MAX])
        if len(vals) > _SCOPE_ITEM_MAX:
            shown += f" 等 {len(vals)} 个"
        parts.append(f"{label}：{shown}")
    return " ｜ ".join(parts)


def _run_position(runs: list[dict[str, Any]], units: list[dict[str, Any]],
                  doc: ParsedDocument, start: int, end: int) -> dict[str, Any] | None:
    """块是不是"一组并列项的中间那一段"？是的话给出它在组里的位置。

    这一点**切分修不好**（组比 T_max 还长时必须切），只能靠块头说清楚：
    `【本块位置】本节并列项第 3–5 条（共 8 条；前 2 条在上一块）`。
    没有这句，块首就是"3、先还款后减免的方案…"，谁也不知道这是谁的第 3 条。
    """
    for run in runs:
        run_end = run["end_pos"] or doc.char_count
        if not (run["start_pos"] < start < run_end):
            continue
        top = [i for i in range(run["start_idx"], run["end_idx"] + 1)
               if _item_number(str(units[i].get("text") or "")) is not None]
        if len(top) < 2:
            return None
        inside = [k + 1 for k, i in enumerate(top) if start <= units[i]["start"] < end]
        if not inside:
            return None
        prev_label = ""
        if inside[0] > 1:
            prev_i = top[inside[0] - 2]
            prev_text = str(units[prev_i].get("text") or "").strip()
            prev_label = re.sub(r"\s+", " ", prev_text.splitlines()[0])[:30] if prev_text else ""
        return {"first": inside[0], "last": inside[-1], "total": len(top),
                "before": inside[0] - 1,
                "after": max(0, len(top) - inside[-1]),
                "prev_label": prev_label}
    return None


def contextualize_chunk(doc: ParsedDocument, view: dict[str, Any], *, start: int,
                        end: int, runs: list[dict[str, Any]] | None = None,
                        units: list[dict[str, Any]] | None = None,
                        judge: "need_mod.Judge | None" = None) -> dict[str, Any]:
    """给单个块做语境化。

    零模型调用是默认路径（`judge=None` 就是纯规则）；传 `judge` 才走 S1/S2 判定，
    且判定**只决定块头加哪几行**，`text` 永远逐字。同样的输入 + 同样的准则版本
    → 同样的输出（判定器自带缓存）。"""
    text = doc.content_md[start:end]
    crumbs = crumbs_at(doc, start)
    # 章节信息有两种口径，别混：**位置**归 `section_at`（引用/小标题标注要它），
    # **整块主旨**归 `section_owning`（覆盖率口径）。只用一个会把"标题+整节"的块
    # 归到文档根节点，块头两条都变成文档标题、互相重复。
    section = section_owning(view, start, end) or section_at(view, start)
    caption = caption_for(section, start)
    own_label = _first_line_label(text)
    preceding, pre_skip = _preceding_line(doc.content_md, start)
    preceding_text = ""
    if preceding and not (start <= preceding[0] < end):
        preceding_text = re.sub(r"\s+", " ", doc.content_md[preceding[0]:preceding[1]])
    else:
        preceding = None

    # 曾经在这里算"要不要往正文插补注"；补注已下线，so 列表恒空（保留字段给诊断口径）。
    resolved: list[dict[str, Any]] = []
    deictic = _DEICTIC.findall(text)
    refs = references_in(view, start, end)
    run_pos = (_run_position(runs, units, doc, start, end)
               if runs and units else None)
    # 缺口判定：规则（0 调用）+ 可选判定器（S1 闸门 / S2 分类）。
    # 结论只驱动块头，不驱动切分 —— 切分错了要在切分层改，别用注入掩盖。
    caps = [c.get("text") for c in (section or {}).get("captions") or [] if c.get("text")]
    verdict = need_mod.judge_need(text, doc_title=str(view.get("title") or ""),
                                  captions=caps, judge=judge)
    needs = set(verdict.get("needs") or ())

    # 块头是**自动生成的元数据**，不是原文。锚定校验必须拒绝引用它，所以第一行写死这句话。
    # 里面"结构事实"（章节/形态/位置/本块内《X》）由解析层算，"语义"（指代指向、
    # 适用范围）由 `doc_view.v5` 的模型产出 —— 两者都不许当出处。
    lines: list[str] = ["【块头信息·自动生成，非原文，不可作为出处锚定】"]
    if crumbs:
        # 正文自己已经以这一节的标题开头时（52 块里 42 块如此），【章节】只写**上层链**，
        # 别再复读一遍标题 —— 复读对模型没有新信息，只是加 token。
        chain = list(crumbs)
        first_body = text.lstrip().lstrip("#").strip().split("\n")[0].strip()
        if len(chain) > 1 and first_body.startswith(chain[-1].strip()):
            chain = chain[:-1]
        lines.append("【章节】" + " > ".join(chain))
    # 块头只留**正文里读不到**的东西。已删除的两行：
    #   「本块讲什么」—— 规则版是"标题去编号"（和【章节】重复），模型版是 gist（默认关）；
    #   「本块形态」  —— 是不是表格、几行几列、列名，正文里一眼可见。
    # `subject` / `shape` 仍作为**数据字段**算出来（报告/统计在用），只是不进块头。
    if own_label:
        caption = {"text": own_label}
    subject = _subject_line(section, caption)
    if own_label and not section:
        subject = own_label
    scope = _scope_line(section, view)
    if scope:
        lines.append("【适用范围】" + scope)
    # 「本块形态」整行已删除：这块是表格、几行几列、列名叫什么，**正文里全都看得见**，
    # 复述一遍等于给每块多塞 30–60 字。唯一正文里没有的是"表名"——表头被切到上一块时，
    # 块首只剩 `|` 行，那才补一行【表名】（52 块里只有 8 块需要）。
    cap_text = str((caption or {}).get("text") or "").strip()
    if cap_text and _squash_text(cap_text) not in _squash_text(text):
        lines.append("【表名】" + cap_text)

    if run_pos:
        # 切分层的"整组不拆"只能保住放得进 T_max 的组；放不进时必须切开，
        # 那就让块自己知道"我是第几条到第几条"，这是唯一诚实的做法。
        tail = []
        if run_pos["before"]:
            tail.append(f"前 {run_pos['before']} 条在上一块")
        if run_pos["after"]:
            tail.append(f"后 {run_pos['after']} 条在下一块")
        hint = ("（共 %d 条%s）" % (run_pos["total"],
                                    "；" + "，".join(tail) if tail else ""))
        if run_pos.get("prev_label"):
            # L1：只说"上一条叫什么"，不复制它的正文 —— 复制会进两个块，抽取就有重复。
            hint += f"；上一条：{run_pos['prev_label']}"
        lines.append(f"【本块位置】本节并列项第 {run_pos['first']}–{run_pos['last']} 条" + hint)
    elif "B" in needs and preceding_text:
        # L2：不在编号组里（比如块从正文中间切开），位置行说不清，只能摘一段上文。
        # 上限 120 字、标注全局 span，下游据此知道这段不是本块的正文。
        quote = preceding_text[:_PRECEDING_CHARS]
        cut = "……" if len(preceding_text) > _PRECEDING_CHARS else ""
        span = f"（原文 @{preceding[0]}–{preceding[1]}）" if preceding else ""
        lines.append(f"【上文】{quote}{cut}{span}")
    # 【指代】：模型给了本节"上述/该项 → 指向什么"且这条落在本块里，就补一行。
    # 规则版只记 `deictic_ignored` 计数（说不出指向谁就不注入，宁缺不编）。
    # 注意：**按字符区间筛，不按"本节"筛** —— 块起点落在标题上时，`section` 是那个
    # 标题节，而 `上述…` 可能出现在同一块的后半段（属于下一节）。只看 section 会漏。
    deictic_hits: list[dict[str, Any]] = []
    for sec in view.get("sections") or []:
        for d in sec.get("deictic") or []:
            pos = (d.get("span") or [0, 0])[0]
            if start <= pos < end and all(
                    (x.get("label"), x.get("refers_to")) != (d.get("label"), d.get("refers_to"))
                    for x in deictic_hits):
                deictic_hits.append(d)
    if deictic_hits:
        bits = [f"{d['label']} → {d['refers_to']}" for d in deictic_hits[:2]]
        lines.append("【指代】" + "；".join(bits))
    if refs:
        # 书名在正文里几乎总能看到（实测 19/19 块），把清单再抄一遍是纯 token。
        # 只报**正文里看不见**的那些；全都看得见时，块头只剩一句提醒（这是正文没有的信息）。
        titles = list(dict.fromkeys(str(r["title"]) for r in refs))
        missing = [t for t in titles if _squash_text(t) not in _squash_text(text)]
        if missing:
            lines.append("【外部文档】" + "、".join(missing)
                         + " —— 内容不在本文档，不要当作已展开的规则")
        else:
            lines.append("【外部文档】正文所引其他文档的全文不在本文档，不要当作已展开的规则")
    elif "C" in needs:
        # 规则抓到的"裸引用"（正文没写书名号）。只说它指向别处，不搬内容、不补内容。
        loose = next((h for h in verdict.get("rule_hits") or []
                      if h["code"] == "C" and h.get("detail", {}).get("loose")), None)
        if loose:
            lines.append("【外部文档】正文提到“" + loose["detail"]["title"]
                         + "”，内容不在本文档，不要当作已展开的规则")
    context_block = "\n".join(lines)

    return {
        "start": start, "end": end,
        "chars": len(text),
        "list_position": run_pos,
        "text": text,                       # 原文逐字，禁止任何改写
        "crumbs": crumbs,
        "section": (section or {}).get("text"),
        "subject": subject,
        "caption": (caption or {}).get("text"),
        "preceding": preceding_text,
        "preceding_skipped": "" if preceding_text else pre_skip,
        "scope": {
            "teams": list((section or {}).get("teams") or []),
            "products": list((section or {}).get("products") or []),
            "systems": list((section or {}).get("systems") or []),
        },
        "context_block": context_block,
        "resolved": resolved,
        "need": verdict,
        "quality": {
            "resolved_refs": len(resolved),
            "external_refs": len(refs),
            "context_chars": len(context_block),
            "deictic_ignored": len(deictic),
            "deictic_resolved": len(deictic_hits),
            "degraded_to": "scope_view",
        },
    }


def render_for_extract(chunk: dict[str, Any]) -> str:
    """**离线交付件**渲染器：背景（块头）在前、原文在后，正文逐字不动。

    注意：块头已从服务 API 下线（`content_mode=extract` 返回 400 `head_retired`）。
    这里保留是因为人读的 `.md` 交付件（`_ctx/*/resolved_*.md`）还需要一段可读背景；
    模型侧（抽取/检索）只吃 `chunks[].content` + `chunks[].tags`。
    """
    parts: list[str] = []
    if chunk.get("context_block"):
        parts.append(chunk["context_block"])
    parts.append("【正文·原文逐字，可作为出处锚定】")
    parts.append(chunk.get("text") or "")          # 补注已下线，交付件也用原文逐字
    return "\n".join(parts)


def contextualize_partition(doc: ParsedDocument, part: Partition, view: dict[str, Any],
                            *, key: str | None = None,
                            judge: "need_mod.Judge | None" = None) -> dict[str, Any]:
    """整份分区做语境化 → `resolved` 分区（与原始分区块块一一对应）。

    `judge=None` → 纯规则（零调用，默认）；传判定器才走 S1/S2。
    """
    units = structural_units(doc)
    runs = _numbered_runs(units)
    chunks: list[dict[str, Any]] = []
    for chunk in part.chunks:
        item = contextualize_chunk(doc, view, start=chunk.start, end=chunk.end,
                                   runs=runs, units=units, judge=judge)
        item["chunk_id"] = chunk.chunk_id
        item["unit_from"], item["unit_to"] = chunk.unit_from, chunk.unit_to
        item["boundary_kind"] = chunk.boundary_kind
        chunks.append(item)
    return {
        "schema_version": RESOLVE_SCHEMA_VERSION,
        "doc_id": doc.doc_id,
        "source_path": doc.source_path,
        "content_sha256": view.get("content_sha256"),
        "doc_view_schema": view.get("schema_version"),
        "candidate": part.candidate,
        "key": key or f"{part.candidate}@{part.token_limit or ''}",
        "k": len(chunks),
        "model_calls": sum(int((c["need"].get("jev") or {}).get("calls") or 0)
                           for c in chunks),
        "need_source": sorted({c["need"].get("source") or "rules" for c in chunks}),
        "chunks": chunks,
        "stats": {
            "chunks_with_context": sum(1 for c in chunks if c["context_block"]),
            "chunks_with_subject": sum(1 for c in chunks if c["subject"]),
            "resolved_refs": sum(c["quality"]["resolved_refs"] for c in chunks),
            "external_refs": sum(c["quality"]["external_refs"] for c in chunks),
            "deictic_ignored": sum(c["quality"]["deictic_ignored"] for c in chunks),
            "avg_context_chars": round(
                sum(c["quality"]["context_chars"] for c in chunks) / max(1, len(chunks)), 1),
            "chunks_needing": sum(1 for c in chunks if c["need"].get("needs")),
            "needs_rule_only": sum(1 for c in chunks
                                   if c["need"].get("needs")
                                   and c["need"].get("source") == "rules"),
            "needs_from_jev": sum(1 for c in chunks
                                  if set(c["need"].get("needs") or ())
                                  - set(c["need"].get("rule_codes") or ())),
            "needs_weak": sum(len(c["need"].get("weak") or ()) for c in chunks),
            "needs_unresolved": sum(len(c["need"].get("unresolved") or ()) for c in chunks),
        },
    }


def verify_resolved(doc: ParsedDocument, resolved: dict[str, Any]) -> list[str]:
    """自检：resolved 分区必须能逐块对回原文（这是锚定能不能成立的前提）。"""
    problems: list[str] = []
    for c in resolved.get("chunks") or []:
        got = doc.content_md[c["start"]:c["end"]]
        if got != c["text"]:
            problems.append(f"chunk {c.get('chunk_id')}: text 与原文切片不一致")
        for item in c.get("resolved") or []:
            a, b = item["span"]
            if not (0 <= a < b <= len(c["text"])):
                problems.append(f"chunk {c.get('chunk_id')}: 插注 span 越界 {item['span']}")
                continue
            if c["text"][a:b] != item["from"]:
                problems.append(
                    f"chunk {c.get('chunk_id')}: 插注 from 与原文不符 "
                    f"{item['from']!r} != {c['text'][a:b]!r}")
    return problems