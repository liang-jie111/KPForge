"""块的"缺口判定"：规则兜底 + JEV-27B 主判据。

**服务路径不使用判定器**（`kpforge/service/chunker.py` 恒传 `judge=None`）。原因见
`view_model.py`：块级"要不要补上下文"已经没有决策空间 —— 语义（讲什么/对谁生效/角色/
指代指向）由 `doc_view.v5` 一次调用全量给出并写进 `chunks[].tags`，结构事实（章节/形态/
位置/本块内引用）由解析层确定性计算。实测两道闸门（S1 要不要补 + S2 缺哪一类）是
1.38 次/块，只比规则多认出 21 块里的 1 块。判定器保留下来只做**离线对照**
（`kpforge enrich-frozen --jev`，见 `KPForge-切分方案`第 11–13 页的实测数据）。

为什么不是纯规则、也不是纯模型：见 `capabilities/chunk_contextualize.md`。
一句话——规则是**结构事实**（首行是不是表格行、条目序数、有没有 `《X》`），零调用、可测、
但必然漏（块可能从正文中间切开；引用可能不带书名号）；模型能补这两类漏，但它的输出
不能直接当"要不要注入"的开关（六选一里 `none` 概率从不到 0.7，argmax 必误判），
只能做**二分类闸门 + 有条件分类**。

流程（实测平均 1.16 次调用/块）：

    S0 rule_hits()      0 调用   确定性信号，总能给出可锚定的 span
    S1 gate (noul)      每块 1 次  "这块需不需要补信息"（双峰分布，阈值不敏感）
    S2 classify(choice) 按需 1 次  仅"闸门判需要"时问类别（与规则是否命中无关：代码里
                                    gate_p >= GATE_THRESHOLD 就发这次调用）
    combine()           0 调用    需要 = 规则 ∪ 强模型标签；弱标签只留痕

设计约束：
* **判定结果必须可复现**：同一文本 + 同一准则版本 → 同一结论（缓存按 sha 命中）；
* **判定不能改变正文**：它只决定块头加哪几行，`text` 永远逐字；
* **失败必须可见**：服务不可用 → 退回纯规则并在 `source` 里写明，不静默。
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable

NEED_SCHEMA_VERSION = "chunk_need.v1"

#: 判定准则版本。改准则必须改它 —— 否则缓存会把旧结论当新结论用。
CRITERIA_VERSION = "criteria.2026-02-04"

#: 判定器选项（对外，带中文后缀）与内部短码一一对应。
#: 内部一律用短码：规则、模型、块头动作三者共用同一个码空间，避免"A"和"A_缺主语"来回转。
LABELS: tuple[str, ...] = ("A_缺主语", "B_缺上文", "C_缺外部内容", "E_零内容指代")
CODE_OF = {lab: lab[:1] for lab in LABELS}
LABEL_OF = {v: k for k, v in CODE_OF.items()}

#: 判定准则：**必须拼进 `state`（紧跟 `[state]`），不能放 `question`**。
#: 实测：同一份准则放 question（块之后）准确率 1/10，放 state（块之前）8/10。
CRITERIA = (
    "判定准则（请逐条对照本文，不要凭整体印象；每条都要看正例与反例）：\n"
    "**A 缺主语**：光看这块，说不出它是什么东西的名字。"
    "正例：块的第一行直接是表格（以 | 开头），或直接是“……的”“……时”这类半句。"
    "反例：第一行是标题（# 或 ##），或“1、流程图”“2、执行/判断标准（20250528更）”"
    "这种编号小标题 —— 它自己就是名字，不算缺。\n"
    "**B 缺上文**：这块是从中途开始的，前面的内容在别的块里。"
    "正例：第一行以“则/即/且/并/但/此外/同时”开头；或编号项不是从“1、”开始；"
    "或以逗号、顿号、括号开头；或第一行是“……的，应当……”这种缺主语的半句。"
    "反例：第一行是标题或编号小标题；块从“1、”开始。\n"
    "**C 缺外部内容**：这块把规则指向别处，而那些内容不在这块里。"
    "正例：出现《X》这种书名号文档名；即使没有书名号，"
    "像“参照/参见/详见/按照/依据 + 某文档、某流程、某制度、某说明、某规则、"
    "系统提示的办理指引”这种指向别处的内容也算。"
    "反例：规则在本块内讲完了，只是提到某个系统名或产品名。\n"
    "**E 零内容指代**：出现没有实指对象的指代词。"
    "正例：“上述/前述/该项/该标准/前者/以上内容”。"
    "反例：“该合同/此方案/该客户”不算 —— 指代对象的类别已经在词里，"
    "不看前文也知道在说合同、方案、客户。\n"
    "注意：本判定**不考虑**“缺范围”（适用范围是文档级属性，不是块级缺口）。"
)

GATE_PROMPT = ("按上面的判定准则，这块是否需要补信息"
               "（A/B/C/E 任一成立即算需要）？只答 true 或 false。")
CLASSIFY_PROMPT = ("按上面的判定准则，这块缺哪一类信息？都不成立就选 none。"
                   "只选一个最主要的。")

#: 闸门阈值：`p(true)` 双峰（≤0.08 / ≥0.77），0.5 落在空档里，所以不敏感。
GATE_THRESHOLD = 0.5
#: 模型标签采信阈值：>= STRONG 用来注入；[WEAK, STRONG) 只留痕不注入。
STRONG = 0.7
WEAK = 0.5

_ITEM_ANY = re.compile(r"^\s*[（(]?(\d{1,2})[）)]?\s*[、.．]")
_DEICTIC_BARE = re.compile(r"(上述|前述|前者|后者|该项|此项|该标准|以上内容|如上所述)")
_REF_BRACKETED = re.compile(r"《(?P<title>[^》\n]{2,40})》")
#: 不带书名号的指向别处：**宁可多抓**，因为这一类的代价是漏掉一条真实依赖。
_REF_LOOSE = re.compile(
    r"(?:参照|参见|详见|参考|按照|依据|根据)(?:系统)?(?:提示的|其中的|相关的)?"
    r"(?P<what>[\u4e00-\u9fa5A-Za-z0-9（）()·、“”\-]{2,24}?"
    r"(?:文档|流程|制度|说明|规则|指引|办法|方案|政策|手册|规范|通知|标签|计算器))")
_CONTINUATION_HEAD = re.compile(r"^\s*(则|即|且|并|但|此外|同时|另外|还有|[，、；：）)])")


class JudgeUnavailable(RuntimeError):
    """判定服务不可用。调用方必须降级并留痕，不能静默当成"不缺"。"""


# --------------------------------------------------------------------------- #
# S0 规则：确定性信号
# --------------------------------------------------------------------------- #

def _head_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def table_columns(text: str, *, max_cols: int = 4, col_chars: int = 12) -> list[str]:
    """裸表块的列名 —— 读者唯一能拿到的"这块是什么"的线索。"""
    head = _head_line(text)
    if not head.startswith("|"):
        return []
    cells = [c.strip() for c in head.strip("|").split("|")]
    cells = [c.replace("---", "").strip() for c in cells]
    cells = [c for c in cells if c and set(c) - {"-", ":", " "}]
    return [c[:col_chars] for c in cells[:max_cols]]


def loose_refs(text: str) -> list[dict[str, Any]]:
    """不带书名号的"指向别处"。规则能抓的只是**形态**，够不够算缺由闸门定。"""
    out: list[dict[str, Any]] = []
    for m in _REF_LOOSE.finditer(text):
        seg = text[max(0, m.start() - 2): m.end() + 2]
        if "《" in seg:                       # 书名号版本已由 _REF_BRACKETED 覆盖
            continue
        what = m.group("what")
        if what in ("以下规则", "以下流程", "以下要求", "以下标准", "以下步骤"):
            continue                          # "按照以下规则"是回指本块，不是外部依赖
        out.append({"phrase": m.group(0), "what": what,
                    "span": [m.start(), m.end()]})
    return out


def rule_hits(text: str, *, captions: Iterable[str] = ()) -> list[dict[str, Any]]:
    """确定性信号。每个命中都带 `span`，可以被锚定/复核。

    A/B 的判据有个坑（踩过）：**块首是本节登记在册的 caption 时，它自己就是这块的名字**，
    不能判"缺主语"。`2、执行/判断标准（20250528更）` 就被初版规则误判过。
    """
    head = _head_line(text)
    caps = [c for c in captions if c]
    head_is_caption = any(head.startswith(c[:12]) for c in caps)
    hits: list[dict[str, Any]] = []

    if head.startswith("|") and not head_is_caption:
        cols = table_columns(text)
        hits.append({"code": "A", "why": "块首是表格行，没有表名",
                     "span": [0, min(len(head), 80)],
                     "detail": {"columns": cols}})
    else:
        num = _ITEM_ANY.match(head)
        ordinal = int(num.group(1)) if num else None
        if ordinal is not None and ordinal > 1 and not head_is_caption:
            hits.append({"code": "B", "why": f"块首是第 {ordinal} 条，前面还有条目",
                         "span": [0, min(len(head), 80)],
                         "detail": {"ordinal": ordinal}})
        elif _CONTINUATION_HEAD.match(head) and not head_is_caption:
            hits.append({"code": "B", "why": "块首是承接词/标点开头，不是句子起点",
                         "span": [0, min(len(head), 80)],
                         "detail": {"ordinal": None}})

    for m in _REF_BRACKETED.finditer(text):
        hits.append({"code": "C", "why": f"引用了《{m.group('title')}》",
                     "span": [m.start(), m.end()],
                     "detail": {"title": m.group("title")}})
    for ref in loose_refs(text):
        hits.append({"code": "C", "why": f"正文提到“{ref['phrase']}”，内容不在这块",
                     "span": ref["span"], "detail": {"title": ref["what"], "loose": True}})
    for m in _DEICTIC_BARE.finditer(text):
        hits.append({"code": "E", "why": f"“{m.group(1)}”没有实指对象",
                     "span": [m.start(), m.end()], "detail": {}})
    return hits


# --------------------------------------------------------------------------- #
# S1+S2 判定服务
# --------------------------------------------------------------------------- #

class Judge:
    """判定器接口。`judge()` 只回答"要不要补、缺哪类"，不碰正文。"""

    name = "none"
    calls_per_chunk = 0.0

    def judge(self, text: str, doc_title: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


@dataclass
class StubJudge(Judge):
    """测试用：给定结论，不联网。也用于 `--no-jev` 之外的可重复实验。"""

    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    default: dict[str, Any] = field(default_factory=dict)
    name: str = "stub"

    def judge(self, text: str, doc_title: str) -> dict[str, Any]:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        got = dict(self.verdicts.get(key) or self.default)
        got.setdefault("gate_p", 0.0)
        got.setdefault("label", "none")
        got.setdefault("label_p", 0.0)
        got.setdefault("calls", 0)
        return got


class JevJudge(Judge):
    """JEV-27B 判定服务（`/v1/decide`）。

    接口要点（都是实测踩出来的）：
    * 准则拼进 `state`，不是 `question`；
    * 闸门用 `noul`（二分类），分类才用 `choice`；
    * `choice` 的选项里**不放** `D_缺范围`；
    * 结果按 `sha1(准则版本 + 文本 + 问题)` 缓存到磁盘，重跑不重复调用。
    """

    name = "jev-27b"

    def __init__(self, url: str = "http://10.112.2.46:18002/v1/decide", *,
                 cache_path: str | None = None, timeout: float = 90.0) -> None:
        self.url = url
        self.timeout = timeout
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        self.calls = 0          # 真实 HTTP 调用
        self.cache_hits = 0     # 命中缓存（逻辑上判过、没花钱）
        if cache_path:
            try:
                self._cache = json.loads(open(cache_path, encoding="utf-8").read())
            except (OSError, ValueError):
                self._cache = {}

    # -- 缓存 ------------------------------------------------------------- #

    def _key(self, kind: str, text: str) -> str:
        raw = f"{CRITERIA_VERSION}|{kind}|{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def flush(self) -> None:
        if not self.cache_path:
            return
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(self._cache, fh, ensure_ascii=False, indent=0, sort_keys=True)

    # -- 调用 ------------------------------------------------------------- #

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise JudgeUnavailable(f"{self.url}: {exc}") from exc

    def judge(self, text: str, doc_title: str) -> dict[str, Any]:
        state = f"{CRITERIA}\n\n待判定的块（逐字原文）：\n{text}"
        key = self._key("need", text)
        if key in self._cache:
            self.cache_hits += 1
            return dict(self._cache[key])

        gate = self._post({"kind": "noul", "state": state, "question": GATE_PROMPT})
        self.calls += 1
        gate_p = float((gate.get("probabilities") or {}).get("true", 0.0))
        out: dict[str, Any] = {"gate_p": round(gate_p, 3), "label": "none",
                               "label_p": 0.0, "calls": 1, "doc_title": doc_title}
        if gate_p >= GATE_THRESHOLD:
            cls = self._post({"kind": "choice", "state": state,
                              "question": CLASSIFY_PROMPT,
                              "options": ["none", *LABELS]})
            self.calls += 1
            label = str(cls.get("choice") or "none")
            out["label"] = label
            out["label_p"] = round(float((cls.get("probabilities") or {}).get(label, 0.0)), 3)
            out["calls"] = 2
        if self.cache_path:
            self._cache[key] = out
        return dict(out)


# --------------------------------------------------------------------------- #
# 合并：规则 ∪ 模型
# --------------------------------------------------------------------------- #

def judge_need(text: str, *, doc_title: str = "", captions: Iterable[str] = (),
               judge: Judge | None = None) -> dict[str, Any]:
    """对一块做缺口判定，返回可直接写进 `resolved` 的结论（也用于审计）。"""
    hits = rule_hits(text, captions=captions)
    rule_codes = sorted({h["code"] for h in hits})
    verdict: dict[str, Any] = {
        "schema_version": NEED_SCHEMA_VERSION,
        "criteria_version": CRITERIA_VERSION,
        "rule_codes": rule_codes,
        "rule_hits": hits,
        "jev": None,
        "needs": list(rule_codes),
        "weak": [],
        "unresolved": [],
        "source": "rules",
    }
    if judge is None:
        return verdict
    try:
        got = judge.judge(text, doc_title)
    except JudgeUnavailable as exc:
        verdict["source"] = "rules(judge_unavailable)"
        verdict["judge_error"] = str(exc)[:200]
        return verdict

    verdict["jev"] = got
    label, label_p = got.get("label") or "none", float(got.get("label_p") or 0.0)
    code = CODE_OF.get(label, "")
    needs = set(rule_codes)
    source = "rules"
    if code and label_p >= STRONG:
        needs.add(code)
        source = "rules+jev"
    elif code and label_p >= WEAK:
        verdict["weak"].append(code)           # 只留痕，不注入
        source = "rules+jev"
    elif got.get("gate_p", 0.0) >= GATE_THRESHOLD and not code:
        # 闸门说要补，但分类给不出可信标签：留痕等人看，不瞎猜
        verdict["unresolved"].append({"gate_p": got.get("gate_p"), "label": label})
        source = "rules+jev"
    verdict["needs"] = sorted(needs)
    verdict["source"] = source
    return verdict


def action_for(code: str, hits: list[dict[str, Any]]) -> str:
    """缺口 → 动作。判据是确定性的：能修切点就修切点，否则注入；本函数只管注入侧的形态。"""
    return {
        "A": "inject_table_name",     # 【本块讲什么】追加列名
        "B": "inject_position",       # 【本块位置】/【上文】；组放得下时应改切点（切分层负责）
        "C": "inject_pointer",        # 【外部文档】只给指针，不搬内容
        "E": "inject_antecedent",     # 【指代】先行词，不替换正文
    }.get(code, "log_only")