"""文档级「全文视图」`doc_view`：回答两个问题——**这块讲什么、对谁生效**。

上一版的教训（用户直接指出的）：把全文里所有专名抽成一"袋子实体"没有用。块拿到
`系统：ICRM系统、outer库、核身验证码、工作台、强核身` 这样的清单，仍然不知道该用哪个，
清单越长越像噪音。而且 `此方案`/`该合同` 这类**现场指代**根本不影响知识完整性——
从"若该合同历史有减免记录，需升级"推出规则，不需要知道是哪份合同。

所以这一版只抽**约束理解的三类东西**：

1. **章节主题**：这一节讲什么（标题去掉编号），以及节内的编号小标题（`2、执行/判断标准`）；
2. **适用范围**：这一节的团队 / 产品 / 系统范围（只在**本节正文里出现**的才列，
   团队可从"适用团队"继承）—— 这直接决定知识点的适用边界；
3. **外部依赖**：`参考《减免办理说明（二线版）》` 这类**内容不在本文档**的引用，
   不标出来下游就会以为规则已完整。

术语定义（`术语：解释`）保留，但语料里常常一条都没有 —— 那是如实，不是失败。

**不做**：现场指代消解（该/此 + 名词）、实体全量清单。它们不决定"这条知识是否完整"，
做了只会让背景块变长、把真正的信息淹掉。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from ..parse.base import ParsedDocument

VIEW_SCHEMA_VERSION = "doc_view.v3"

# 产品编号：`滴水贷（4301）`。业务文档里 3~5 位数字编号就是产品 ID。
_PROD_CODE = re.compile(
    r"(?P<name>[\u4e00-\u9fa5A-Za-z]{2,12})\s*[（(]\s*(?P<code>[0-9]{3,5})\s*[）)]")
# **没有白名单了**（2026-11-27 删除）：固定词表既漏（`客户关怀团队`/`监管客诉部HD团队`
# 根本不在表里）又误（把 `升级二线` 里的 `二线` 当团队）。改成**按形状/后缀归类**：
# 名字来自"声明段里的列举项"，再由后缀判断它是系统还是团队。
_SYSTEM_SUFFIX = ("系统", "平台", "APP", "app", "工作台", "库", "中台", "门户")
_TEAM_SUFFIX = ("团队", "组", "线", "席", "部", "中心", "专线", "专员", "岗", "班")
_SCOPE_SEP = re.compile(r"[、，,；;/|\n]+")     # 换行也是分隔符（列举常按行排）
_SCOPE_TAIL = re.compile(r"[（(][^）)]{0,20}[）)]\s*$")     # 尾部括注：`（20261014更）`
# 引用的其他文档：内容不在本文档里，属于"知识不完整"的主要来源
_DOC_REF = re.compile(r"《(?P<title>[^》\n]{2,40})》")
# 节内编号小标题（`1、流程图` `2、执行/判断标准（20250528更）`）—— 段落形态的二级标签
_CAPTION = re.compile(r"^(?P<text>[0-9０-９]{1,2}\s*[、.．]\s*[^\n|]{1,50})$")

# 术语定义只认两种可信形态：行首词条 `术语：解释`、`X，是指Y`
_TERM_DEF_LINE = re.compile(
    r"^[\s\-*|]*\**(?P<term>[\u4e00-\u9fa5A-Za-z0-9]{2,16})\**[：:]\s*(?P<def>[^\n]{4,80})$",
    re.MULTILINE)
_TERM_DEF_SENT = re.compile(
    r"(?P<term>[\u4e00-\u9fa5]{2,16})\s*[，,]\s*是指\s*(?P<def>[^\n。；]{4,80})")
_BAD_TERM_HEAD = ("或", "且", "并", "若", "则", "如", "当", "注", "例", "客户标签", "正式件")
_BAD_DEF_CHARS = ("<br>", "|", "：", "（1）", "（2）", "：“")

_BACKGROUND_SECTIONS = ("适用团队", "适用范围", "适用对象", "术语", "说明")
# 只有这些标题的节才算"适用范围声明段"。`_scope_of()` 在声明段里也**只认列举行**，
# 不认句子 —— 正文里"需升级二线办理"这种动作句不是本篇的适用范围。
SCOPE_DECL_SECTIONS = ("适用团队", "适用范围", "适用对象", "适用产品", "适用系统",
                       "适用场景", "业务范围", "权限")
# 显式限定句式：只有这种句子才构成"本节的范围"，否则文中出现产品名只是**提到**。
_SCOPE_CLAIM = re.compile(
    r"[^。；\n]{0,20}(?:仅|仅限|只适用|只针对|不适用|适用于|适用对象)[^。；\n]{0,40}")
_SECTION_LABEL = re.compile(r"^\s*(?:[一二三四五六七八九十]+[、.]|[0-9]{1,2}[、.])\s*")
_DATE_NOTE = re.compile(r"[（(]\s*20[0-9]{6}[^）)]*[）)]\s*$")


def content_sha(doc: ParsedDocument) -> str:
    return hashlib.sha256(doc.content_md.encode("utf-8")).hexdigest()


def _span(a: int, b: int) -> list[int]:
    return [int(a), int(b)]


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _uniq(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return out


def heading_paths(doc: ParsedDocument) -> list[dict[str, Any]]:
    """标题清单（层级 + span + deco + 路径），是结构与面包屑的唯一数据源。"""
    out: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    for block in doc.blocks:
        if block.kind != "heading":
            continue
        level = int(block.level or 1)
        text = str(block.text or "").strip()
        if not text:
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        out.append({
            "level": level,
            "text": text,
            "span": _span(block.start, block.end),
            # 渲染前缀（`## `）的起点：切分在 deco 前下刀，块的 start 可能比标题内容
            # 起点小几个字符；面包屑要按 deco 比，否则"块首就是标题"会漏掉自己。
            "deco": int(block.deco_start if block.deco_start is not None else block.start),
            "path": [t for _, t in stack],
        })
    return out


def section_ranges(doc: ParsedDocument) -> list[dict[str, Any]]:
    """每个标题管辖的区间（到下一个同级或更高级标题为止）。

    **边界用 deco（`## ` 的起点）而不是内容起点**：切分是在 deco 前下刀，块的起点因此
    常常正好落在 deco 上、比内容起点小 3 个字符；用内容起点划分区，这些块会被判给
    **上一节**（实测 `## 三、减免策略` 开头的块被归到"二、客户协商减免处理流程"，
    于是"本块讲什么"整个错位）。
    """
    heads = heading_paths(doc)
    out: list[dict[str, Any]] = []
    for i, head in enumerate(heads):
        end = len(doc.content_md)
        for later in heads[i + 1:]:
            if later["level"] <= head["level"]:
                end = int(later.get("deco", later["span"][0]))
                break
        out.append({"text": head["text"], "level": head["level"],
                    "path": head["path"],
                    "span": _span(int(head.get("deco", head["span"][0])), end),
                    "start": head["span"][1], "end": end})
    return out


def subject_of(heading_text: str) -> str:
    """章节主题 = 标题去掉编号与日期批注。"""
    t = _SECTION_LABEL.sub("", heading_text.strip())
    t = _DATE_NOTE.sub("", t).strip()
    return t or heading_text.strip()


def _captions_in(body: str, base: int, limit: int = 52) -> list[dict[str, Any]]:
    """节内**段落形态的小标题**（`2、执行/判断标准（20250528更）` 这类）。

    它们没套 Word 标题样式，切分时会被切到上一块，于是表格块开头就是表头 ——
    这是"孤零零的执行标准"的根因。收进视图后，块据此知道自己属于哪个小标题。
    """
    out: list[dict[str, Any]] = []
    pos = 0
    for line in body.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith("|"):
            m = _CAPTION.match(stripped)
            if m and not stripped.endswith("。"):
                text = _squash(m.group("text"))
                if 2 <= len(text) <= limit:
                    lead = len(line) - len(line.lstrip())
                    out.append({"text": text,
                                "span": _span(base + pos + lead,
                                              base + pos + lead + len(text))})
        pos += len(line)
    return out


# 动作词：一行里出现这些词就说明它是**句子**（在讲怎么处理），不是范围列举。
_SCOPE_ACTION_WORDS = ("升级", "转办", "转为", "转至", "转交", "转给", "转入", "转二线",
                       "办理", "执行", "处理", "联系", "告知", "确认", "申请", "提交",
                       "发送", "拨打", "引导", "参照", "参考",
                       # 单字虚词：只保留"句子才有的"，`转` 单字不能用 —— 团队名
                       # `监管直转线` 里就带"转"（实测被误杀）。
                       "若", "如", "需", "则", "应", "须", "请")


def _scope_list_lines(body: str) -> str:
    """声明段里**只保留列举形态的行**：`热线、在线、投诉专线、3999监管线`。

    这一步是拦"从一句正文里提到就算"的关键闸门。实测事故：`需升级二线办理提前结清`
    出现在说明段，`二线` 因此被当成团队写进 `doc_scope`。列举行（顿号/逗号分隔的短
    名词串）才是范围声明，句子不是。
    """
    keep: list[str] = []
    for raw in body.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        if "|" in line:                    # 表格行：里面是限额/场景，不是适用范围声明
            continue
        if not line or len(line) > 120:
            continue
        # **显式限定句**也是范围声明（`本流程仅适用于投诉专线、3999监管线。`）——
        # 这类句子带"仅/仅限/适用于/不适用"，原文自己就把范围说清楚了。
        if _SCOPE_CLAIM.search(line):
            keep.append(line)
            continue
        if line[-1] in "。；;，、,：:":
            continue
        if any(w in line for w in _SCOPE_ACTION_WORDS):
            continue
        keep.append(line)
    return "\n".join(keep)


_SCOPE_GENERIC = {"系统", "产品", "团队", "执行", "系统名", "产品名", "团队名",
                  # 处置层级 / 版本标记：出现率很高但都不是名字
                  "一线", "二线", "三线", "四线", "一线版", "二线版", "上挂版"}


def _is_scope_name(name: str) -> bool:
    """像不像一个"适用范围里的名字"（团队/系统/产品）。

    **不看固定词表**：只排除明显不是名字的东西 —— 空串、纯数字/日期、句子（带标点或
    动作词）、过长、通用类别词、处置层级词（`一线/二线`）。
    """
    if not name or len(name) < 2 or len(name) > 12:
        return False
    if name in _SCOPE_GENERIC:
        return False
    if any(ch.isspace() for ch in name):
        return False                                          # 带空格 = 半句，不是名字
    if re.search(r"[0-9０-９]\s*(万元|亿|元|%|个|天|次|条|项|笔|人)", name):
        return False                                          # 金额/数量，不是名字
    if any(w in name for w in ("包括", "以及", "及其", "等", "或者", "和", "与")):
        return False                                          # 句中的并列成分，不是名字
    if re.fullmatch(r"[0-9０-９.．/()（）年月日\-]+", name):
        return False                                          # 纯数字/日期
    if any(ch in name for ch in "。；;：:，,！!？?"):
        return False                                          # 句子
    if any(w in name for w in _SCOPE_ACTION_WORDS):
        return False
    if name.startswith(("（", "(")) and name.endswith(("）", ")")):
        return False
    return True


def _scope_of(body: str, *, list_only: bool = False) -> dict[str, Any]:
    """一节正文里出现的产品/系统/团队 —— **只列本节真的提到的**。

    光秃秃的类别词（`系统`/`产品`/`团队`）不算名字：它们只是句子里的普通名词
    （实测 `系统：系统、APP、ICRM系统` 里第一个 `系统` 就是这么来的），进了 `doc_scope`
    等于给下游一个假团队/假系统。
    """
    if list_only:
        # 显式限定句（`本流程仅适用于投诉专线、3999监管线。`）只取**限定词之后**的部分；
        # 排除句（`不适用于…`/`…除外`）整句跳过 —— 排除项不是"适用范围"，抽进去就是反的。
        rows: list[str] = []
        for ln in _scope_list_lines(body).splitlines():
            if any(neg in ln for neg in ("不适用", "除外", "不含")):
                continue
            m = _SCOPE_CLAIM.search(ln)
            rows.append(ln[m.end():] if m else ln)
        body = "\n".join(rows)
    products = _uniq([f"{_squash(m.group('name'))}（{m.group('code')}）"
                      for m in _PROD_CODE.finditer(body)])
    systems: list[str] = []
    teams: list[str] = []
    for token in _SCOPE_SEP.split(body):
        name = _SCOPE_TAIL.sub("", _squash(token)).strip()
        name = re.sub(r"^[0-9０-９]{1,2}[、.．]\s*", "", name)      # `1、热线`
        name = name.strip("：:。、，,;；|*>-　 ")
        if not _is_scope_name(name):
            continue
        if re.search(r"[（(][0-9]{3,5}[）)]", name):               # 已带编号 → 产品名
            products.append(name)
        elif name.endswith(_SYSTEM_SUFFIX):
            systems.append(name)
        elif name.endswith(_TEAM_SUFFIX):
            teams.append(name)
        else:
            teams.append(name)                                    # 兜底：声明段里的裸名词当团队
    if "outer库" in body and "outer库产品" not in products:
        products.append("outer库产品")
    return {"products": _uniq([x for x in products if x not in _SCOPE_GENERIC]),
            "systems": _uniq([x for x in systems if x not in _SCOPE_GENERIC]),
            "teams": _uniq([x for x in teams if x not in _SCOPE_GENERIC])}


def _definitions(text: str) -> list[dict[str, Any]]:
    terms: dict[str, dict[str, Any]] = {}

    def good(term: str, definition: str) -> bool:
        return bool(term and definition and len(term) <= 16
                    and not term.startswith(_BAD_TERM_HEAD)
                    and not any(c in definition for c in _BAD_DEF_CHARS))

    for regex, kind in ((_TERM_DEF_LINE, "glossary"), (_TERM_DEF_SENT, "definition")):
        for m in regex.finditer(text):
            term = _squash(m.group("term")).strip(" ，,。；、")
            definition = _squash(m.group("def")).strip(" ，,。；、")
            if not good(term, definition):
                continue
            slot = terms.setdefault(term, {"name": term, "definition": definition,
                                           "span": _span(m.start("term"), m.end("def")),
                                           "kind": kind})
            if len(definition) > len(slot["definition"]):
                slot.update({"definition": definition,
                             "span": _span(m.start("term"), m.end("def"))})
    return sorted(terms.values(), key=lambda t: t["name"])


def _doc_title(doc: ParsedDocument) -> str:
    """第一个**不是编号节**的标题行才是文档标题。

    实测坑：`停催停拨办理指引` 正文第一行就是 `一、适用团队`，早先直接把它当文档标题，
    于是"适用团队"这一节在取文档级范围时被当成"标题节"跳过了 —— 整篇的团队范围全丢。
    """
    for block in doc.blocks:
        if block.kind != "heading":
            continue
        text = str(block.text or "").strip()
        if not text or _SECTION_LABEL.match(text):
            continue
        return text
    return ""


_COL_NAME_MAX = 12        # 列名超过这个长度就不是"列名"，是正文
_COL_LIST_MAX = 4


def table_shape(rows: list[str]) -> str:
    """把"这张表是什么形态"说清楚 —— 只描述结构，不动内容。

    列名必须**封顶**：实测《客户协商减免处理流程》的"参考话术"表，表头单元格是整段
    客服话术（200+ 字），原样拼进块头会让块头（292 字）比正文（306 字）还长，
    而信息量是零。列名过长时只报列数，不抄内容。
    """
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    data_rows = max(0, len(rows) - 2)
    base = f"Markdown 表格，{data_rows} 行数据 × {len(header)} 列"
    readable = [h for h in header[: _COL_LIST_MAX] if h and len(h) <= _COL_NAME_MAX]
    if len(readable) == min(len(header), _COL_LIST_MAX) and readable:
        base += "（列：" + " / ".join(readable) + "）"
    return base + "；按行阅读，每行是一条独立规则"


def _table_summary(body: str) -> dict[str, Any]:
    rows = [ln for ln in body.splitlines() if ln.strip().startswith("|")]
    if len(rows) < 3:
        return {"tables": 0}
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    return {"tables": 1, "table_rows": max(0, len(rows) - 2),
            "table_cols": header, "table_shape": table_shape(rows)}


#: 正文里的**章节**序号行。允许带 `#` 前缀（未降级的标题本身就是正文的一部分）。
#: 只认中文数字+顿号：`1、流程图` 这类是节内小标题（caption），把它也算成章节
#: 会让审计凭空多出一堆"孤儿编号"。
_SEC_NUM_RE = re.compile(r"^(?:#{1,6}\s*)?([一二三四五六七八九十]+)、")
_HEADING_MARK_RE = re.compile(r"^#{1,6}\s*")


def structure_audit(text: str, sections: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """用**正文**审**节树**：零模型调用、确定性，且不拿节树当自己的参照。

    为什么需要它：G2（孤儿标题）、G3（跨节块）、`defect_rate` 都是
    "切分 vs 节树"的一致性指标 —— **节树自己错的时候，它们会自洽地报完美**。
    实测（`_scratch/plain/m3_mixed.md`：把 `三、`/`四、` 的 `##` 删掉当正文）：
    三节被糊成一块 2380 token，而 `defect_rate=0.0`、G1–G6 全过、`status=ok`。

    这里换一个方向审：正文里明明写着 `三、`、`四、`，节树里却没有对应的节
    → 节树漏节。这件事与切分无关，**任何切分都无法"通过"它**。

    三条信号：

    | 字段 | 含义 | 实测 |
    |---|---|---|
    | `numbering_orphans` | 正文有该章节号，节树无对应节 | m3 = 2，纯文本 = 6 |
    | `empty_leaf_sections` | 叶子节只有标题没有正文（假标题特征） | m1 = 1 |
    | `sections == 0` | 一个节都没认出来 | 纯文本 v1 |

    `empty_leaf_sections` 只算**叶子**：父节只挂标题、正文全在子节里是正常写法，
    把它算成"假标题"会造成误报。

    **`blocking` 与 `reasons` 必须分开读**：`no_sections` 是**正常输入**（扫描件、
    纯文本文档本来就没有标题层级），它只说"别拿节树当参照"，不是"这份文档有问题"；
    而 `numbering_orphans` / `empty_leaf_sections` 是**节树自相矛盾**，意味着由节树
    派生的切分（c1）不可信。两者混成一个布尔量，纯文本文档会被直接判死 —— 而那正是
    c2/c3 存在的理由。
    """
    body_nums: list[str] = []
    for ln in text.splitlines():
        m = _SEC_NUM_RE.match(ln.strip())
        if m:
            body_nums.append(m.group(1))

    in_tree: set[str] = set()
    for sec in sections:
        path = sec.get("path") or []
        title = _HEADING_MARK_RE.sub("", str(path[-1] if path else "")).strip()
        m = _SEC_NUM_RE.match(title)
        if m:
            in_tree.add(m.group(1))

    orphans = [n for n in body_nums if n not in in_tree]

    spans = [(int(s["span"][0]), int(s["span"][1]), s)
             for s in sections if s.get("span")]
    empty_leaves: list[str] = []
    for a, b, sec in spans:
        if any(a < a2 and b2 <= b for a2, b2, _ in spans):
            continue                       # 父节：正文在子节里，正常
        heading = _HEADING_MARK_RE.sub("", str(sec.get("text") or "")).strip()
        own = _HEADING_MARK_RE.sub("", text[a:b].strip()).strip()
        if heading and own[len(heading):].strip() == "":
            empty_leaves.append(str((sec.get("path") or [""])[-1])[:40])

    reasons: list[str] = []
    if not sections:
        reasons.append("no_sections")
    if orphans:
        reasons.append("numbering_orphans")
    if empty_leaves:
        reasons.append("empty_leaf_sections")
    # `blocking` = 能说明"节树自相矛盾"的那些。两条排除：
    #   * `no_sections`：没有节是**正常输入**，不构成对文档的判断；
    #   * 一个节都没有时，`numbering_orphans` 只是"没有树"的必然结果（正文有编号、
    #     树是空的），不是"树说错了" —— 拿它去阻断会把纯文本文档判死。实测 v1：
    #     sections=0、孤儿=6，如果算作矛盾，扫描件语料永远选不出东西。
    blocking: list[str] = []
    if sections:
        blocking = [r for r in reasons if r != "no_sections"]
    return {
        "numbering_lines": len(body_nums),
        "numbering_in_tree": len(in_tree),
        "numbering_orphans": len(orphans),
        "orphan_examples": orphans[:6],
        "empty_leaf_sections": len(empty_leaves),
        "empty_leaf_examples": empty_leaves[:3],
        "sections": len(sections),
        # 能否拿节树当评判参照（False 时 G2/G3/defect_rate 全部失去参照）
        "trusted": not reasons,
        # 需要阻断"由节树派生的候选"（c1）的理由；空 = 不阻断
        "blocking": blocking,
        "reasons": reasons,
    }


def build_doc_view(doc: ParsedDocument, *, judge: Any | None = None,
                   filename: str = "") -> dict[str, Any]:
    """抽文档视图。

    `judge=None`（默认）：v3 **纯规则、零模型调用** —— 同一份原文永远产出同一份视图。
    `judge=BedrockViewJudge(...)`：v4 **模型产出语义 + 规则校验**（P0）。规则那套结构字段
    （`span`/`path`/`captions`/`tables`/`structure_audit`）一格不动，模型只填语义：标题、
    文档角色、owners/产品/团队/系统、外部文档、术语、全局口径、每节 `gist`/`role`。
    模型失败/校验不过 → 原样返回规则视图并记原因，调用方拿到的永远是完整视图。
    """
    text = doc.content_md
    title = _doc_title(doc)
    secs = section_ranges(doc)

    # 文档级范围：来自"适用团队"这类设定段
    doc_scope: dict[str, list[str]] = {"teams": [], "products": [], "systems": []}
    for sec in secs:
        if not any(k in sec["text"] for k in _BACKGROUND_SECTIONS):
            continue
        if title and sec["text"].strip() == title:
            continue
        body = text[sec["start"]:sec["end"]].strip()
        if not body or body[0] == "|":
            continue
        # 节正文常常从自己的标题行开始（`# 一、适用团队\n\n热线、在线…`）：
        # 去掉标题行本身，别把整段都丢掉（早先按 `body[0] in "|#"` 整段 continue，
        # 导致 `停催停拨办理指引` 的适用团队段从来没被读过）。
        body = re.sub(r"^(?:#+\s*[^\n]*\n)+", "", body).strip()
        cut = body.find("\n#")
        if cut > 0:
            body = body[:cut]
        snippet = re.sub(r"\s*#+\s*$", "", body.strip())[:300]
        if not snippet:
            continue
        scope = _scope_of(snippet, list_only=True)
        for key in ("teams", "products", "systems"):
            doc_scope[key] = _uniq(doc_scope[key] + scope[key])

    # 节内小标题**按最深归属分配**：一级标题的区间覆盖全文，若不区分就会把
    # "二、客户协商减免处理流程" 里的小标题也算到文档标题那一节的账上，于是
    # "本块讲什么"张冠李戴（实测：文档标题块被标成 `… › 1、流程图`）。
    all_captions = [cap | {"pos": cap["span"][0]}
                    for cap in _captions_in(text, 0, limit=80)]
    section_spans = [(int(sec["span"][0]), int(sec["span"][1])) for sec in secs]

    def _owner(pos: int) -> int:
        best, best_w = -1, None
        for idx, (a, b) in enumerate(section_spans):
            if a <= pos < b:
                w = b - a
                if best_w is None or w < best_w:
                    best, best_w = idx, w
        return best

    owned: dict[int, list[dict[str, Any]]] = {}
    for cap in all_captions:
        owned.setdefault(_owner(cap["pos"]), []).append(cap)

    sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(secs):
        body = text[sec["start"]:sec["end"]]
        # **范围只认"声明"，不认"提到"**：`不可引导APP还款` 里出现 APP 不等于
        # "本节只适用于 APP"。上一版对整节做正则收割，把 4 个产品 5 个系统抄进
        # 几乎每个块的块头 —— 那正是"孤零零的实体"，与这一块讲的规则无关。
        is_declaration = any(k in sec["text"] for k in _BACKGROUND_SECTIONS)
        if is_declaration:
            scope = _scope_of(body, list_only=True)
        else:
            claims = " ".join(m.group(0) for m in _SCOPE_CLAIM.finditer(body))
            scope = _scope_of(claims) if claims else {"teams": [], "products": [], "systems": []}
        sections.append({
            "text": sec["text"],
            "subject": subject_of(sec["text"]),
            "level": sec["level"],
            "path": sec["path"],
            # `span` 必须用 section_ranges 给的 **deco 边界**（块起点可能正好等于 deco）
            "span": list(sec["span"]),
            "captions": [{k: c[k] for k in ("text", "span")}
                         for c in owned.get(idx, [])],
            **scope,
            "tables": _table_summary(body)["tables"],
        })

    references: list[dict[str, Any]] = [
        {"title": f"《{_squash(m.group('title'))}》",
         "span": _span(m.start(), m.end())}
        for m in _DOC_REF.finditer(text)]

    view: dict[str, Any] = {
        "schema_version": VIEW_SCHEMA_VERSION,
        "doc_id": doc.doc_id,
        "source_path": doc.source_path,
        "content_sha256": content_sha(doc),
        "content_chars": len(text),
        "title": title,
        "doc_scope": doc_scope,
        "sections": sections,
        "references": references,
        "stats": {
            "sections": len(sections),
            "captions": sum(len(s["captions"]) for s in sections),
            "references": len(references),
            # 结构自检：下游的 select 用它决定"节树能不能当评判参照"
            "structure_audit": structure_audit(text, sections),
            "generated_by": "rules_only",
            "model_calls": 0,
            "policy": "scope_focused",   # 只抽"讲什么 + 对谁生效 + 外部依赖"
        },
    }

    if judge is None:
        return view
    # 模型路线：把**全文与文件名**临时挂上（`_` 前缀，合并时会被剥掉），
    # 让骨架渲染能拿到 1-based 行号与节内文本。
    from .view_model import build_model_view, view_sha

    view["_text"] = text
    view["_filename"] = filename or (doc.source_path or "")
    cfg = None
    try:                                  # 模式/上限从 config 读，缺省按全文
        from ..config import DEFAULT_CONFIG as cfg  # type: ignore[assignment]
    except Exception:                     # pragma: no cover
        cfg = None
    merged, why = build_model_view(
        view, text.split("\n"), judge,
        mode=getattr(cfg, "view_model_mode", "full"),
        max_input=getattr(cfg, "view_model_max_input", 160000),
        max_batches=getattr(cfg, "view_model_max_batches", 8),
        hard_input=getattr(cfg, "view_model_hard_input", 250000),
        deadline=getattr(cfg, "view_model_deadline", 420.0),
        gist=bool(int(getattr(cfg, "view_gist", "0") or 0)))
    merged = {k: v for k, v in merged.items()}
    if why:
        merged["stats"]["model_view_error"] = why
    merged["stats"]["view_sha"] = view_sha(merged)
    return merged


def section_at(view: dict[str, Any], pos: int) -> dict[str, Any] | None:
    """`pos` 落在**最深的那一节**（一级标题的区间覆盖全文，不能拿它当归属）。

    实测：一级标题"客户协商减免处理流程"的区间一直到文末，按"第一个命中"返回会把
    每个块都归到文档根节点，等于没有章节信息。
    """
    best: dict[str, Any] | None = None
    best_w = -1
    for sec in view.get("sections") or []:
        start, end = sec["span"]
        if start <= pos < end:
            width = end - start
            if best is None or width < best_w:
                best, best_w = sec, width
    return best


def section_owning(view: dict[str, Any], start: int, end: int, *,
                   min_share: float = 0.5) -> dict[str, Any] | None:
    """**块**归属的那一节：按覆盖率取最深，而不是按块首位置取。

    为什么要两个函数：`section_at` 回答"这个位置在哪一节"（小标题、引用标注要用它），
    `section_owning` 回答"这个块主要讲哪一节"。块首可能正好落在上一节的尾巴上：
    `[0,61)` 这个块是"文档标题 + 一、适用团队"整节，按位置取会归到文档根节点，
    于是 `【章节】` 和 `【本块讲什么】` 都变成文档标题（两块字一模一样，零信息）。
    """
    best: dict[str, Any] | None = None
    best_key: tuple[float, int] | None = None
    span_len = max(1, end - start)
    for sec in view.get("sections") or []:
        a, b = sec["span"]
        overlap = min(end, b) - max(start, a)
        if overlap <= 0:
            continue
        share = overlap / span_len
        if share < min_share:
            continue
        # **最窄者优先**：文档根节点的区间覆盖全文，任何块对它的覆盖率都是 1.0，
        # 一旦按"覆盖率高者优先"排序，根节点永远赢，块头两条又都变回文档标题。
        key = (b - a, -round(share, 3))
        if best_key is None or key < best_key:
            best, best_key = sec, key
    return best


def caption_for(section: dict[str, Any] | None, pos: int, *,
                near: int = 120) -> dict[str, Any] | None:
    """本块的归属小标题（`span[0] ≤ pos` 里最后一个）。

    两种形态都要认，一条规则都覆盖：
    * **块自己就是小标题**：切点挪到小标题之前后，块首正是 `2、执行/判断标准`，
      它的 span[0] ≈ pos，属于"起点 ≤ pos"；
    * **块在小标题之后**：小标题留在上一块，span[0] 明显小于 pos，也是最后那个。

    `near` 参数只为兼容旧调用保留，不再参与判定（历史实现按"±near 最近优先"，会把块
    中途出现的规则行当成本块小标题，见函数体注释里的两个实测反例）。
    """
    caps = (section or {}).get("captions") or []
    if not caps:
        return None
    # 归属规则：**最后一个"起点不晚于块起点"的小标题**，而不是"离块起点最近的那个"。
    # 旧的"±near 最近优先"会犯两类错（实测同一篇 doc 里各出现一次）：
    #   * 块中途出现的规则行（如 `(3) 豁免成分需选择…；`）被登记成 caption，它离块起点
    #     很近，就赢过了真正管着这一块的 `10、提交豁免任务时需注意：`；
    #   * 真正的小标题离块起点 > 120 字时（正文长、编号条目多），两边都不匹配 → 什么都不给。
    # 用"起点 ≤ 块起点"的最后一个，两种情况都对：块自己就是小标题时 span[0] ≈ pos 也算。
    governing = [c for c in caps if c["span"][0] <= pos]
    if not governing:
        return None
    return max(governing, key=lambda c: c["span"][0])


def references_in(view: dict[str, Any], start: int, end: int) -> list[dict[str, Any]]:
    return [r for r in view.get("references") or []
            if start <= r["span"][0] < end]


def crumbs_at(doc: ParsedDocument, pos: int) -> list[str]:
    """`pos` 所在的章节路径（文档标题 > 一级 > 二级…）。

    先把 `pos` 跳到后面第一个非空白字符再比：块起点常常是换行/空白，差一个字符就会让
    "块首就是这条标题"的块把标题丢出面包屑。
    """
    text = doc.content_md
    while pos < len(text) and text[pos] in "\n\r\t ":
        pos += 1
    stack: list[tuple[int, str]] = []
    for head in heading_paths(doc):
        if int(head.get("deco", head["span"][0])) > pos:
            break
        while stack and stack[-1][0] >= head["level"]:
            stack.pop()
        stack.append((head["level"], head["text"]))
    path = [t for _, t in stack]
    title = _doc_title(doc)
    if title and (not path or path[0] != title):
        path = [title] + path
    return path