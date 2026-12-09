"""`doc_view.v5`：**模型产出语义**，规则只当校验器。

v3 的方向错了：用正则去*产生*"这节讲什么、对谁生效"。正则能*检查*语义，不能*生成*
语义 —— 实测两个真实文档，`_TEAM` 闭集漏掉 3 个团队（客户关怀 / 监管客诉部HD /
客诉保障HD），`_PROD_CODE` 只认 `名称（3-5位数字）` 形态所以 products 全空，
`subject_of()` 产出的"本块讲什么"其实就是标题去编号，`_CAPTION` 还会把正文条目
（`4、操作停催后，需按照系统弹框的话术…`）误当小标题。

所以这一版反过来：**模型读骨架、产出语义，每条事实必须带 (行号, 逐字引用)**，规则
只回答一个问题 —— "这个引用在那一行里真的逐字存在吗？"。编造的实体必然引不到原句，
于是被确定性丢弃（`dropped`，带原因，不静默），错误率不随模型变强而漂移。

**边界**（和 c1/c2/c3 的分工不能混）：
  * 视图只影响**块头与 tags**，绝不驱动切分 —— 切点仍由结构/门禁决定；
  * 模型只读**骨架**（标题大纲 + 每节首段 + 《》清单），不读全文，避免它对着正文编细节；
  * 一次调用/文档（`S1`），缓存 key = 内容 sha + prompt 版本 + 模型，重跑不再花钱。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .context import SCOPE_DECL_SECTIONS       # 只取常量，不引入循环依赖（context 不 import 本模块）

# 视图 **结构** 版本。加/删/改字段必须升（块级 `kp_ctx` 与它绑定）。
# v4 → v5：sections 加 `deictic`/`bare_refs`，references 加 `source=model` 条目。
VIEW_MODEL_VERSION = "doc_view.v5"
# 改 prompt 语义（不是改错别字）就**必须**升版本：缓存 key 含它，不升会拿旧口径的旧结果
PROMPT_VERSION = "view.v4.4"

# 枚举：收窄到下游真正会分支的几种，别让模型自由发挥造标签。
# `doc_role`（文档体裁：操作指引/流程规范/…）已删除（2026-11-27）：没有任何消费者，
# 留着就是"为了语境化而语境化"；且一旦进 prompt 会变成"文档体裁 → 模态"的先验。
# 节级 `role` 已删除（2026-11-27）：块级文体标签对知识点抽取无益，反而会把模态判断带偏。

MAX_GIST_CHARS = 40          # 块头一行，长了下游 prompt 会被噪音淹
# **输出一律不截断**（截断会把正确的长值截成残句，如 `doc_scope` 曾把第 5 个团队砍掉）。
# 下面这个常量只是"像不像一个名字/标题"的**合理性上限**，用于拒收模型把整句当名字的情况，
# 不用于裁剪任何要输出的值。
MAX_NAME_CHARS = 140
MAX_ITEMS = 12               # 文档级每类实体上限（v2 的教训：一大袋实体 = 噪音）

# 零内容指代：只认这些"没有实指对象"的词（和 need.py 的规则白名单同一套）
DEICTIC_WORDS = ("上述", "前述", "前者", "后者", "该项", "此项", "该标准",
                 "以上内容", "如上所述")


SYSTEM_PROMPT = """你是文档结构分析师。给你一份业务文档的**全文**（逐行给出，每行前缀 `L<行号>|`），
你要通读全文，产出这份文档的语义视图，供下游把长文切成片段时给每片补背景。

铁律：
1. 只输出 JSON，不要解释。
2. 每一条事实必须给 `line`（骨架里给出的行号）和 `quote`（**逐字复制**那一行里的片段，
   不少于 4 个字、不要改字、不要拼接两行）。搜索不到原文依据的，宁可不输出。
3. `label` 必须是 `quote` 里出现过的写法，不许自己改写、翻译、缩写、加书名号。
4. 不确定就不写。缺项比编造安全：缺了我们回退到结构规则，编了会污染下游。
5. 只写**这几类**东西：文档是什么、谁执行、管谁（产品/客户群/机构）、涉及哪些系统、
   内容不在本文档的引用、本文档自建的术语、全局口径。**不要**罗列文中出现的所有名词，
   也不要复述正文细节。
6. 全文已在手里，**指代必须消解到原文说法**：看到"上述/该项/该标准…"就往前找它真正指的那条
   内容，用原文里的说法（≤20 字）填进 `refers_to`，并把那条内容所在行的 `refers_quote` 给出来。
   找不到确切指向（正文确实没写）就整条不写 —— 下游会当成"缺上下文"处理，不会当成已消解。
"""


USER_PROMPT = """## 文档全文（逐行，`L<行号>|` 是可引用的行号）

{payload}

## 输出 JSON（严格按这个结构，没有依据的字段给空数组或省略）

输出顺序固定按下面的键序：**先 title / sections，再实体**。内容多到写不下时，
宁可少写实体，也必须把 `sections` 写全（节级信息是下游最需要的）。

```json
{{
  "title": {{"label": "文档标题（带版本，如《提前结清处理流程（一线版）》去掉书名号）",
             "line": 1, "quote": "原文里的标题行逐字片段"}},
  // 若全文里**没有任何**标题行（文档直接从"一、…"开始），给：{{"label": "由文件名的标题",
  //   "line": 0, "quote": ""}} —— 这种情况我们会拿文件名核对，编的标题会被丢掉。
  "sections": [{{"line": 12, {gist_field}"scope_delta": [],
                "deictic": [], "bare_refs": []}}],
  "owners": [{{"label": "执行团队/角色，用原文写法", "line": 12, "quote": "原文片段"}}],
  "products": [{{"label": "产品名（可含编号）", "line": 5, "quote": "原文片段"}}],
  "teams": [{{"label": "团队/队列", "line": 5, "quote": "原文片段"}}],
  "systems": [{{"label": "系统名", "line": 5, "quote": "原文片段"}}],
  "external_docs": [{{"label": "《X》原样抄", "line": 30, "quote": "原文片段"}}],
  "definitions": [{{"label": "术语", "value": "一句话解释（≤40字，用原文措辞）",
                    "line": 20, "quote": "原文片段"}}],
  "global_notes": [{{"label": "全局口径/生效条件/单位等，≤40字", "line": 8, "quote": "原文片段"}}],
}}
```

`owners` / `products` / `teams` / `systems` 的硬性要求（**这是最容易出错的地方**）：
只能取自**声明适用范围的段落**（标题形如"适用团队/适用范围/适用对象/适用产品/适用系统/权限"），
且必须是那段里的**列举项**（`热线、在线、投诉专线` 这种）。正文流程句子里顺带提到的词
（`需升级二线办理提前结清`、`则升级二线`、`转二线处置`）**不是适用范围的声明**，一个都不许写；
拿不准就整段不给 —— 我们会用"所在行是否落在声明段内"来校验，写错了会被丢掉。

`sections` 每条按这个结构（就是上面 `sections` 里的元素定义）：
```json
{{"line": 12,
  {gist_line}"scope_delta": [{{"label": "本节独有的适用限制", "line": 12, "quote": "原文片段"}}],
  "deictic": [{{"label": "上述", "refers_to": "停催释放条件",
                "line": 44, "quote": "上述",
                "refers_quote": "停催释放条件", "refers_line": 12}}],
  "bare_refs": [{{"label": "学生客户处理流程", "line": 88,
                  "quote": "参照学生客户处理流程"}}]}}
```

节级两条补充要求：
* `deictic`：只收**没有实指对象**的指代词，`label` 必须从
  `上述 / 前述 / 前者 / 后者 / 该项 / 此项 / 该标准 / 以上内容 / 如上所述` 里取；
  `refers_to` 写它指的那个东西（用**文档里已有的说法**，≤20 字），并给 `refers_quote`
  （那条内容所在行里的逐字片段）与 `refers_line`（它所在的行号）；找不到确切指向就整条不写。
* `bare_refs`：只收**没有书名号**但内容不在本文档的引用（"参照/详见/根据 …流程/制度/说明"），
  `label` 去掉"参照/详见"这类词，只留文档名；`quote` 给原文里那一句。
{gist_hint}

要求：`sections` 必须覆盖全文里出现的**每一个**一级/二级标题（按它的行号），
一节一条，顺序与骨架一致。**不要**给 `role`（"本节属于流程/规则/示例"这类标注）：块级文体
与知识点模态不是一回事，那样只会把抽取带偏。
"""



_GIST_FIELD_ON = '"gist": "这一节在解决什么问题（≤30字，动词开头，不要重复标题）", '
_GIST_FIELD_OFF = ""
_GIST_HINT_ON = ("""* `gist` 不许把标题换个说法复读（例如标题"三、停催标准"不能写"""
                 """\"讲的是停催标准"）。""")
_GIST_HINT_OFF = "* 不要输出 `gist` 字段（下游不消费摘要，正文已在块里）。"


def user_prompt(*, gist: bool = False, payload: str = "{payload}") -> str:
    """按开关拼 user prompt：关掉 gist 时模板里那两处直接消失（省输出 token）。"""
    return USER_PROMPT.format(
        payload=payload,
        gist_field=("" if not gist else _GIST_FIELD_ON),
        gist_line=(_GIST_FIELD_ON if gist else _GIST_FIELD_OFF),
        gist_hint=(_GIST_HINT_ON if gist else _GIST_HINT_OFF),
    )

# --------------------------------------------------------------------------- #
# 调用端（Bedrock Converse；本机的公司代理只对 httpx 放行，urllib/requests 会 418）
# --------------------------------------------------------------------------- #

class ViewJudgeUnavailable(RuntimeError):
    """模型不可用（缺 key / 连不上 / 返回坏 JSON）。调用方必须回退到规则视图。"""


@dataclass
class BedrockViewJudge:
    """AWS Bedrock（DeepSeek 3.2）Converse 客户端，只做"投喂文本 -> JSON 视图"一件事。"""

    url: str
    api_key: str
    model: str = "deepseek.v3.2"
    proxy: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096          # 全文投喂时 sections 论条输出，2600 会被截断
    timeout: float = 180.0
    retries: int = 2                     # 公司代理偶发 502/超时，退避重试
    gist: bool = False                   # 节级摘要已下线（下游不消费；开着=付钱产出再丢弃）
    deadline_at: float | None = None     # time.monotonic() 绝对时点；预算用尽就不再发起
    cache_path: str | None = None
    calls: int = 0
    cache_hits: int = 0
    last_ms: int = 0
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    def available(self) -> bool:
        return bool(self.url and self.api_key)

    def _key(self, payload: str) -> str:
        raw = f"{PROMPT_VERSION}|{self.model}|{payload}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path or self._cache:
            return
        try:
            with open(self.cache_path, encoding="utf-8") as fh:
                self._cache = json.load(fh) or {}
        except (OSError, ValueError):
            self._cache = {}

    def flush(self) -> None:
        if not self.cache_path:
            return
        try:
            with open(self.cache_path, "w", encoding="utf-8") as fh:
                json.dump(self._cache, fh, ensure_ascii=False, indent=0,
                          sort_keys=True)
        except OSError:
            pass

    def _post(self, payload: str) -> dict[str, Any]:
        body = {
            "messages": [{"role": "user", "content": [
                {"text": user_prompt(gist=self.gist, payload=payload)}]}],
            "system": [{"text": SYSTEM_PROMPT}],
            "inferenceConfig": {
                "temperature": min(max(float(self.temperature), 0.0), 1.0),
                "maxTokens": int(self.max_tokens),
                "topP": 0.1,
            },
        }
        try:
            import httpx
        except Exception as exc:  # pragma: no cover - 依赖缺失
            raise ViewJudgeUnavailable("httpx 不可用，无法调用 Bedrock") from exc
        # 单次请求的超时不能超过**剩余总预算**：否则 300s×重试×批数 会把一次
        # /v1/chunk 拖到几十分钟，调用方（KS）先超时、这边还在重试。
        budget = float(self.timeout)
        if self.deadline_at is not None:
            left = self.deadline_at - time.monotonic()
            if left < 5:
                raise ViewJudgeUnavailable(f"deadline 用尽（剩余 {max(0.0, left):.0f}s）")
            budget = min(budget, left)
        try:
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(budget),
                "headers": {"Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"},
            }
            if self.proxy:
                kwargs["proxy"] = self.proxy
            last: Exception | None = None
            for attempt in range(max(0, int(self.retries)) + 1):
                try:
                    with httpx.Client(**kwargs) as client:
                        resp = client.post(self.url, json=body)
                        if resp.status_code >= 500:      # 502/503/504：代理或上游抖动
                            raise ViewJudgeUnavailable(
                                f"HTTP {resp.status_code}（第 {attempt + 1} 次）"
                                f": {resp.text[:160]}")
                        if resp.status_code >= 400:
                            raise ViewJudgeUnavailable(
                                f"HTTP {resp.status_code}: {resp.text[:160]}")
                        resp.raise_for_status()
                        data = resp.json()
                    last = None
                    break
                except ViewJudgeUnavailable as exc:
                    last = exc
                except Exception as exc:
                    last = exc
                if attempt < int(self.retries):
                    if self.deadline_at is not None and self.deadline_at - time.monotonic() < 10:
                        break                       # 预算不够再试了，别白等
                    time.sleep(1.5 * (attempt + 1))
            if last is not None:
                raise ViewJudgeUnavailable(f"{self.url}: {last}")
        except Exception as exc:
            raise ViewJudgeUnavailable(f"{self.url}: {exc}") from exc
        text = ""
        for item in ((data.get("output") or {}).get("message") or {}).get(
                "content", []) or []:
            if isinstance(item, dict) and "text" in item:
                text += item["text"]
        if not text.strip():
            raise ViewJudgeUnavailable("模型返回空文本")
        return {"text": text, "usage": data.get("usage") or {}}

    def judge(self, payload: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """返回 `(解析后的视图 JSON, 调用元信息)`；坏 JSON 抛 `ViewJudgeUnavailable`。"""
        self._load_cache()
        key = self._key(payload)
        meta = {"model": self.model, "prompt_version": PROMPT_VERSION,
                "cache_hit": False, "calls": 1}
        if key in self._cache:
            self.cache_hits += 1
            meta.update(cache_hit=True, calls=0)
            return dict(self._cache[key]), meta
        if self.deadline_at is not None and self.deadline_at - time.monotonic() < 5:
            raise ViewJudgeUnavailable(          # 预算用尽：连请求都不发
                f"deadline 用尽（剩余 {max(0.0, self.deadline_at - time.monotonic()):.0f}s）")
        started = time.time()
        raw = self._post(payload)
        self.calls += 1
        self.last_ms = int((time.time() - started) * 1000)
        parsed, salvaged = parse_view_json_status(raw["text"])
        if parsed is None:
            raise ViewJudgeUnavailable("模型返回的不是 JSON")
        meta.update(usage=raw.get("usage"), ms=self.last_ms,
                    json_salvaged=salvaged)
        if self.cache_path:
            self._cache[key] = parsed
            self.flush()
        return parsed, meta


@dataclass
class StubViewJudge:
    """测试用：直接返回预置 JSON，`calls` 计数照常走。"""

    payload: dict[str, Any]
    calls: int = 0
    cache_hits: int = 0
    last_ms: int = 0

    def available(self) -> bool:
        return True

    def judge(self, skeleton: str) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls += 1
        return dict(self.payload), {"model": "stub", "prompt_version": PROMPT_VERSION,
                                    "cache_hit": False, "calls": 1}


def _closers_for(frag: str) -> str | None:
    """算出把这个前缀补成合法 JSON 需要的收尾字符（字符串被截断就先补引号）。"""
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in frag:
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
            stack.append("]" if ch == "[" else "}")
        elif ch in "]}":
            if not stack:
                return None
            stack.pop()
    tail = ('"' if (in_str and not esc) else "") + "".join(reversed(stack))
    return tail


def _salvage_json(text: str, *, max_tries: int = 400) -> dict[str, Any] | None:
    """被 `maxTokens` 截断的 JSON：把前缀补成合法 JSON，能救回多少算多少。

    大 payload（全文投喂）更容易撞上输出上限；丢掉尾部几节也比整份视图丢掉好 ——
    校验层会把没依据的条目丢掉，剩下的节照样能用（`meta.json_salvaged=True` 会记下来）。
    """
    t = text[text.find("{"):] if "{" in text else ""
    if not t:
        return None
    trimmed = t.rstrip()
    step = max(1, len(trimmed) // max_tries)
    cuts = sorted(set(range(len(trimmed), 0, -step)) | {len(trimmed), 1}, reverse=True)
    for cut in cuts:
        frag = trimmed[:cut].rstrip()
        if not frag.endswith(("}", "]", '"', ",", ":", "{")) and not any(
                frag.endswith(x) for x in ("true", "false", "null", "0", "1", "2", "3",
                                           "4", "5", "6", "7", "8", "9")):
            continue
        frag = frag.rstrip(",")
        closers = _closers_for(frag)
        if closers is None:
            continue
        try:
            data = json.loads(frag + closers)
        except ValueError:
            continue
        if isinstance(data, dict) and (data.get("sections") or data.get("title")):
            return data
    return None


def parse_view_json_status(text: str) -> tuple[dict[str, Any] | None, bool]:
    """返回 `(视图 JSON, 是否抢救过)`；被截断时退到最近的完整边界救回前面几节。"""
    orig = (text or "").strip()
    t = orig
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    if fence:
        t = fence.group(1)
    else:
        start, end = t.find("{"), t.rfind("}")
        if start >= 0 and end > start:
            t = t[start:end + 1]
    try:
        data = json.loads(t)
        return (data, False) if isinstance(data, dict) else (None, False)
    except ValueError:
        # 抢救用**原文**（含被截断的尾巴），别用上面切过头的片段
        data = _salvage_json(orig)
        return (data, True) if isinstance(data, dict) else (None, False)


def parse_view_json(text: str) -> dict[str, Any] | None:
    """模型爱在 JSON 外面套 ```json 围栏 —— 剥掉再解析，失败返回 None。"""
    return parse_view_json_status(text)[0]


# --------------------------------------------------------------------------- #
# 骨架：给模型看什么（只给大纲 + 每节首段，不给全文）
# --------------------------------------------------------------------------- #

_SQUASH = re.compile(r"\s+")
_SECTION_HEAD = re.compile(r"^\s*#{1,6}\s+")


_NO_LIMIT = 1_000_000


def _one_line(text: str, limit: int | None = None) -> str:
    """压成单行；**默认不截断**（只有明确需要"合理性上限"时才传 limit）。"""
    line = _SQUASH.sub(" ", (text or "").strip())
    return line if limit is None else line[:limit]


def build_fulltext(view: dict[str, Any], lines: Sequence[str], *,
                   start: int = 1, end: int | None = None, part: int = 1,
                   parts: int = 1) -> str:
    """把**全文逐行**渲染给模型（`L<n>|` 前缀就是可引用行号）。

    为什么不再裁成骨架：指代消解（`上述/该项` 指的是哪条）需要看到上下文，
    骨架每节只带 4 行正文，指代对象经常根本不在里面 —— 模型只能瞎猜或干脆不写。
    一整篇 2~8k 字符的文档直投，token 完全可接受（实测单次 10~50 秒）。
    """
    n = len(lines)
    last = n if end is None else min(end, n)
    head = [f"文档名（来自文件名，仅供参考）: {view.get('_filename') or ''}",
            f"总行数 {n}；本{'批' if parts > 1 else '次'}投喂 L{start}–L{last}"
            + (f"（全文共 {parts} 批，这是第 {part} 批）" if parts > 1 else ""),
            "下面每一行前缀 `L<行号>|` 就是该行的行号，引用时严格用它。"]
    if parts > 1 and part > 1:
        head.append("（这不是第一批：文档级字段(title/owners/products/teams/"
                    "systems/external_docs/definitions/global_notes) 一律给空，避免重复计数。）")
    out = ["\n".join(head)]
    for i in range(max(1, start), last + 1):
        out.append(f"L{i}| {lines[i - 1]}")
    return "\n".join(out)


def plan_batches(view: dict[str, Any], lines: Sequence[str], *,
                 max_input: int = 160000, max_batches: int = 8,
                 hard_input: int = 250000) -> list[tuple[int, int]]:
    """把全文切成**尽量少、且每批尽量大**的批次（1-based、闭区间）。

    目标是"让模型尽可能一次看全"：批数不是常量，而是由文档大小推出来的 ——
    先按 `max_input` 试，装不下就把**每批放大**到 `总长 / max_batches`（上限 `hard_input`），
    这样 N 批里每批都尽可能接近模型的真实上下文容量，而不是"每批死守 8k 字符"。
    边界优先落在节标题行，单节超预算时按行硬切；实在塞不进 `max_batches` 批就返回 []
    （调用方退回骨架模式）。
    """
    n = len(lines)
    cost = [len(x) + 6 for x in lines]

    def seg_cost(a: int, b: int) -> int:
        return sum(cost[a - 1:b])

    total = seg_cost(1, n)

    def pack(budget: int) -> list[tuple[int, int]] | None:
        batches: list[tuple[int, int]] = []
        start = 1
        while start <= n:
            if seg_cost(start, n) <= budget:
                batches.append((start, n))
                break
            # 往后找"装得下的最远章节边界"（尽量塞满）
            best = 0
            for c in [x for x in cuts if x > start] + [n + 1]:
                if c - 1 < start:
                    continue
                if seg_cost(start, c - 1) <= budget:
                    best = c - 1
                else:
                    break
            if best and best < n:
                batches.append((start, best))
                start = best + 1
            else:                                   # 单节就超预算：按行硬切
                a, acc = start, 0
                while a <= n and acc + cost[a - 1] <= budget:
                    acc += cost[a - 1]
                    a += 1
                cut = max(start, a - 1)
                batches.append((start, cut))
                start = cut + 1
            if len(batches) > max_batches:
                return None
        # 合并过小的尾批（<预算 1/4）
        if len(batches) >= 2:
            a1, b1 = batches[-2]
            a2, b2 = batches[-1]
            if seg_cost(a2, b2) < budget // 4 and seg_cost(a1, b2) <= budget:
                batches = batches[:-2] + [(a1, b2)]
        return batches if len(batches) <= max_batches else None

    cuts: list[int] = [1]
    for sec in view.get("sections") or []:
        span = sec.get("span") or []
        if span:
            line_no = _line_of_char(lines, int(span[0]))
            if line_no and 1 < line_no <= n:
                cuts.append(line_no)
    cuts = sorted(set(cuts))

    budget = min(int(max_input), int(hard_input))
    if total <= budget:
        return [(1, n)]
    # 关键：批数不够就**把批放大**，而不是硬按固定大小切成一堆批次
    for _ in range(4):
        batches = pack(budget)
        if batches is not None:
            return batches
        needed = max(2, -(-total // budget))                     # 当前预算需要几批
        new_budget = min(hard_input, -(-total // max(1, max_batches)) + 1)
        if new_budget <= budget:
            return []
        budget = max(budget + 1, new_budget)
        if -(-total // budget) > max_batches:
            return []                                           # 已到安全线，退骨架
        _ = needed
    return []


def build_skeleton(view: dict[str, Any], lines: Sequence[str], *,
                   max_chars: int = 6000) -> str:
    """把规则视图的章节树渲染成模型能读的骨架（带 1-based 行号，供引用校验）。"""
    out: list[str] = []
    title_line = 0
    for i, raw in enumerate(lines, start=1):
        if raw.strip() and not _SECTION_HEAD.match(raw) and not raw.startswith("|"):
            title_line = i
            break
    out.append(f"文档名（来自文件名，仅供参考）: {view.get('_filename') or ''}")
    if title_line:
        out.append(f"L{title_line}| 首段: {_one_line(lines[title_line - 1], 120)}")

    out.append("\n## 章节大纲（每行前缀 L<行号>| 就是可引用的行号；正文摘录也逐行给了行号）")
    sections = view.get("sections") or []
    for sec in sections:
        span = sec.get("span") or [0, 0]
        line_no = _line_of_char(lines, int(span[0])) if span else 0
        path = " > ".join(sec.get("path") or []) or sec.get("text") or ""
        caps = [c["text"] for c in (sec.get("captions") or [])][:6]
        out.append(f"L{line_no}| {'#' * max(1, int(sec.get('level') or 1))} {path}"
                   + (f" | 节内小标题: {'；'.join(caps)}" if caps else ""))
        if not span:
            continue
        # 本节首几行**逐行**给出（各带自己的行号）：模型引用的是"哪一行"，不是"哪一节"
        budget, shown = 200, 0
        for i in range(line_no, min(len(lines), line_no + 12)):
            raw = lines[i] if i < len(lines) else ""
            text_line = _one_line(raw, 100)
            if not text_line or text_line.startswith(("#", "|")):
                continue
            out.append(f"L{i + 1}| {text_line}")
            budget -= len(text_line)
            shown += 1
            if budget <= 0 or shown >= 4:
                break

    refs = view.get("references") or []
    if refs:
        out.append("\n## 文中出现的跨文档引用（内容不在本文档）")
        for ref in refs[:MAX_ITEMS * 2]:
            span = ref.get("span") or [0, 0]
            line_no = _line_of_char(lines, int(span[0])) if span else 0
            out.append(f"L{line_no}| {ref.get('title')}")

    text = "\n".join(out)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（骨架已截断）"
    return text


def _line_of_char(lines: Sequence[str], char_pos: int) -> int:
    """字符偏移 -> 1-based 行号。"""
    acc = 0
    for i, raw in enumerate(lines, start=1):
        acc += len(raw) + 1
        if acc > char_pos:
            return i
    return len(lines)


# --------------------------------------------------------------------------- #
# 校验：规则当裁判（引不到原句 = 编的，丢）
# --------------------------------------------------------------------------- #

def _squash(s: str) -> str:
    return _SQUASH.sub("", s or "")


def _verify_item(item: Any, lines: Sequence[str], *,
                 allow_drift: int = 1) -> tuple[dict[str, Any] | None, str]:
    """校验一条 `{label,line,quote}`；返回 `(通过项, 原因)`，原因非空表示丢弃。"""
    if not isinstance(item, dict):
        return None, "not_an_object"
    label = _one_line(str(item.get("label") or ""), MAX_NAME_CHARS)
    quote = _one_line(str(item.get("quote") or ""), 200)
    if not label:
        return None, "empty_label"
    if len(label) > MAX_NAME_CHARS:
        return None, "label_too_long"
    if not quote:                       # 只给了 label 没给 quote：拿 label 自己当引用查
        quote = label
    if len(_squash(quote)) < 4 and _squash(quote) != _squash(label):
        return None, "quote_too_short"
    try:
        line = int(item.get("line") or 0)
    except (TypeError, ValueError):
        return None, "bad_line"
    if line <= 0 or line > len(lines):
        return None, "line_out_of_range"
    if _squash(label) not in _squash(quote):
        # 允许模型把 `《X》` 去掉书名号写进 label：只在引文本身含书名号时放行
        name = _squash(label).strip("《》")
        if name not in _squash(quote):
            return None, "label_not_in_quote"

    # ① 行内逐字比对；±1 行也接受（模型常把标题记到下一行）
    for offset in range(0, allow_drift + 1):
        for cand in (line, line + offset, line - offset):
            if cand < 1 or cand > len(lines) or (offset and cand == line):
                continue
            if _squash(quote) in _squash(lines[cand - 1]):
                out = {"label": label, "line": cand, "quote": quote}
                if "value" in item:
                    out["value"] = _one_line(str(item.get("value") or ""), 80)
                return out, "" if cand == line else f"line_drift({line}->{cand})"
    # ② 行号记错了但原文里确实有这句话：留，行号改到真实位置。
    #    铁律是"必须逐字存在"，行号只是定位 —— 因为行号不准就丢实体，等于把模型的
    #    定位能力和它的召回能力绑定在一起（实测第一版把 owners 全丢光，就是这条）。
    needle = _squash(quote)
    for i, raw in enumerate(lines, start=1):
        if needle and needle in _squash(raw):
            out = {"label": label, "line": i, "quote": quote}
            if "value" in item:
                out["value"] = _one_line(str(item.get("value") or ""), 80)
            return out, f"line_corrected({line}->{i})"
    return None, "quote_not_found"


def _verify_gist(gist: Any, section_text: str) -> tuple[str, str]:
    """`gist` 是摘要文本，逐字校验不适用；只查**具体值**有没有凭空造。

    整句做 3-gram 落地率会把正常改写（"客户提出提前结清" vs 原文"客户要求提前结清处理"）
    也判死 —— 实测误杀率太高。所以只对**可以被下游当事实用的具体值**设卡：
    数字（≥2 位）、拉丁串（≥2 字符）、书名号引用 —— 这些必须在该节原文里出现过。
    纯叙述用词放行，块头本身已经标着"非原文、不可锚定"。
    """
    g = _one_line(str(gist or ""), MAX_GIST_CHARS)
    if not g:
        return "", "empty_gist"
    flat = _squash(section_text)
    specifics = (re.findall(r"[0-9]{2,}", g) + re.findall(r"[A-Za-z]{2,}", g)
                 + re.findall(r"《[^》]{2,60}》", g))
    missing = [t for t in specifics if _squash(t) not in flat]
    if missing:
        return "", "gist_fabricated_specific"
    return g, ""


_FILENAME_NOISE = (r"\s*（上挂版）", r"\s*\(上挂版\)", r"\s*（上挂）", r"\s*\(上挂\)",
                   r"\s*（定稿）", r"\s*\(\d+\)\s*$", r"\s*（\d+）\s*$")


_NUMBERED_TITLE = re.compile(r"^\s*(?:[一二三四五六七八九十]+|[0-9]{1,2})\s*[、.．]")
# 节标题行（去掉 markdown `#` 之后再看编号）：`# 三、客户反馈催收问题处理流程`
_MD_HEADING_LINE = re.compile(r"^\s*#+\s*")


def _title_is_missing(rules_view: dict[str, Any]) -> bool:
    """规则视图的"标题"其实不是标题（空 / 编号节标题 / 只有文件名本身）。"""
    t = str(rules_view.get("title") or "").strip()
    if not t:
        return True
    if _NUMBERED_TITLE.match(t):
        return True
    first = str(rules_view.get("first_paragraph") or "").strip()
    return len(t) > MAX_NAME_CHARS or (bool(first) and t == first and _NUMBERED_TITLE.match(first))


def derive_title_from_filename(filename: str) -> str:
    """从文件名派生文档标题：剥扩展名、8 位日期、`（上挂版）`、尾部 `(n)`。

    只用于"正文里根本没有标题"的文档（实测停催停拨就是这样：一上来就是
    `一、适用团队`）。这是确定性推导，不是模型编造 —— KS 侧自己也有同口径的兜底。
    """
    if not filename:
        return ""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    name = re.sub(r".(md|markdown|docx?|pdf|txt|html?)$", "", name, flags=re.I)
    name = re.sub(r"\d{8}", "", name)
    name = re.sub(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", "", name)
    for pat in _FILENAME_NOISE:
        name = re.sub(pat, "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return _one_line(name.replace("()", "").replace("（）", ""))     # 不截断：这是要展示/下发的名字


def _filename_grounded(label: str, filename: str) -> bool:
    """模型给的标题能不能由文件名支撑（剥扩展名/日期/上挂标记后比对）。"""
    if not filename:
        return False
    stem = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = re.sub(r".(md|markdown|docx?|pdf|txt|html?)$", "", stem, flags=re.I)
    stem = re.sub(r"\d{8}", "", stem)
    stem = re.sub(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", "", stem)
    for pat in _FILENAME_NOISE:
        stem = re.sub(pat, "", stem)
    a, b = _squash(stem), _squash(label)
    return bool(a and b) and (b in a or a in b)


_SPLIT = re.compile(r"[、，,；;／/|]")


def _split_label(label: str) -> list[str]:
    """`热线、在线、投诉专线` → 三段；单值原样返回。"""
    parts = [_one_line(p) for p in _SPLIT.split(label or "")]
    parts = [p for p in parts if len(_squash(p)) >= 2]
    return parts if len(parts) > 1 else [label]


def _line_offsets(lines: Sequence[str]) -> list[int]:
    offs, acc = [], 0
    for raw in lines:
        offs.append(acc)
        acc += len(raw) + 1
    return offs


def _span_of(line: int, quote: str, offsets: Sequence[int],
             lines: Sequence[str]) -> list[int]:
    """(行号, 引用片段) → 字符区间。引用在行内找不到（靠漂移命中）时退化为整行。"""
    if line < 1 or line > len(lines):
        return [0, 0]
    base = offsets[line - 1]
    raw = lines[line - 1]
    idx = raw.find(quote) if quote else -1
    if idx < 0:
        return [base, base + len(raw)]
    return [base + idx, base + idx + len(quote)]


def _verify_deictic(items: Any, lines: Sequence[str], offsets: Sequence[int],
                    sec_span: Sequence[int],
                    dropped: list[dict[str, str]]) -> list[dict[str, Any]]:
    """`deictic` 校验：词必须在白名单、原文里真有、指向的东西文档里找得到。"""
    kept: list[dict[str, Any]] = []
    flat_lines = [_squash(x) for x in lines]
    for item in (items or [])[:4]:
        ok, why = _verify_item(item, lines)
        if why and why.startswith(("line_drift", "line_corrected")):
            why = ""
        if why or ok is None:
            dropped.append({"field": "deictic",
                            "label": _one_line(str((item or {}).get("label") or ""), 30),
                            "reason": why or "unverified"})
            continue
        if ok["label"] not in DEICTIC_WORDS:
            dropped.append({"field": "deictic", "label": ok["label"],
                            "reason": "not_a_deictic_word"})
            continue
        refers = _one_line(str((item or {}).get("refers_to") or ""), 20)
        if not refers:
            continue                     # 说不出指向谁，就别注入（宁缺不编）
        if _squash(refers) not in "".join(flat_lines):
            dropped.append({"field": "deictic", "label": ok["label"],
                            "reason": "refers_to_not_grounded"})
            continue
        span = _span_of(ok["line"], ok["quote"], offsets, lines)
        if not (sec_span and sec_span[0] <= span[0] < sec_span[1]):
            dropped.append({"field": "deictic", "label": ok["label"],
                            "reason": "outside_section"})
            continue
        kept.append({"label": ok["label"], "refers_to": refers,
                     "line": ok["line"], "span": span})
    return kept


def verify_view(parsed: dict[str, Any], lines: Sequence[str],
                rules_view: dict[str, Any], *, filename: str = "",
                gist: bool = False) -> dict[str, Any]:
    """把模型输出过一遍校验，返回可直接合并的可信部分（+ 丢弃留痕）。"""
    dropped: list[dict[str, str]] = []
    notes: list[str] = []
    offsets = _line_offsets(lines)
    # **范围类字段的结构闸门**：标签所在行必须落在"适用范围声明段"内。
    # 只有 quote 逐字能对上不够 —— `需升级二线办理` 里真有"二线"，但那是动作句，
    # 不是本篇的适用范围（实测就是它把 `二线` 送进了 doc_scope）。
    scope_spans: list[tuple[int, int]] = [
        (int(sec["span"][0]), int(sec["span"][1]))
        for sec in (rules_view.get("sections") or [])
        if sec.get("span") and any(k in str(sec.get("text") or "")
                                   for k in SCOPE_DECL_SECTIONS)]

    def _in_scope_section(line: int) -> bool:
        if not scope_spans:
            return False                      # 没有声明段 → 不采信任何范围条目
        pos = offsets[line - 1] if 0 < line <= len(offsets) else -1
        return any(a <= pos < b for a, b in scope_spans)

    def collect(key: str, *, cap: int = MAX_ITEMS,
                scope_only: bool = False) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for item in (parsed.get(key) or [])[:cap * 2]:
            ok, why = _verify_item(item, lines)
            if why and why.startswith(("line_drift", "line_corrected")):
                notes.append(f"{key}:{why}")
                why = ""
            if why or ok is None:
                dropped.append({"field": key, "label": _one_line(
                    str((item or {}).get("label") or ""), 40), "reason": why})
                continue
            if scope_only and not _in_scope_section(int(ok.get("line") or 0)):
                dropped.append({"field": key, "label": ok["label"],
                                "reason": "not_in_scope_section"})
                continue
            # 合并 label 拆开：`热线、在线、投诉专线` 是一条引用里的多个值，下游要的是
            # 单值（tags 一条一个实体）。拆完每段都必须在同一句引用里逐字存在。
            for part in _split_label(ok["label"]):
                cand = dict(ok, label=part)
                if all(_squash(cand["label"]) != _squash(k["label"]) for k in kept):
                    kept.append(cand)
        return kept[:cap]

    title_item = parsed.get("title")
    title, title_source = "", ""
    if isinstance(title_item, dict):
        ok, why = _verify_item(title_item, lines)
        # 模型常把首段 `一、适用团队` 当标题引（它确实是第一行）—— 编号开头的不是文档
        # 标题，这条判据和 A1/A2 用的是同一套（`一、` 是一级节，不是标题）。
        if ok and _NUMBERED_TITLE.match(ok["label"]):
            ok, why = None, "title_is_numbered_section"
        # 还有一种更隐蔽的：模型把**某一节的标题**去掉编号后当文档标题
        # （`三、客户反馈催收问题处理流程` → `客户反馈催收问题处理流程`）。它字面确实在
        # 原文里、也能引到行，但引到的那一行本身就是编号节标题行 —— 那是节标题，
        # 不是文档标题（本文档真标题在文件名里，带版本口径 `（一线版）`）。
        if ok:
            line_text = _MD_HEADING_LINE.sub("", str(lines[ok["line"] - 1] if 0 < ok["line"] <= len(lines) else ""))
            if _NUMBERED_TITLE.match(line_text) and _squash(ok["label"]) in _squash(line_text):
                ok, why = None, "title_is_section_heading"
        if ok:
            title, title_source = ok["label"].strip("《》"), "text"
        else:
            label = _one_line(str(title_item.get("label") or "")).strip("《》")
            # 只有"正文里的标题本来就不是标题"（空、或形如 `一、…`/`1、…`）时，才允许
            # 用文件名派生 —— 否则就是拿文件名盖掉文档自己写的标题（实测 sample.docx
            # 的 `第一章 总则` 被盖成 `sample.docx`，这是退化，不是改进）。
            derived = derive_title_from_filename(filename)
            if _title_is_missing(rules_view) and derived:
                # 正文里确实没有标题行（实测停催停拨就这样）：用文件名**确定性**派生，
                # 不采信模型随手写的标题（它可能把 `一、适用团队` 抄过来）。
                title, title_source = derived, "filename"
            else:
                dropped.append({"field": "title", "label": label[:40], "reason": why})


    out: dict[str, Any] = {
        "references_model": [],
        "title": title,
        "owners": collect("owners", scope_only=True),
        "products": collect("products", scope_only=True),
        "teams": collect("teams", scope_only=True),
        "systems": collect("systems", scope_only=True),
        "external_docs": collect("external_docs", cap=MAX_ITEMS * 2),
        "definitions": collect("definitions"),
        "global_notes": collect("global_notes"),
        "sections": [],
    }

    # 节级：按行号匹配到规则视图里的那一节（模型只给 line + gist）
    sec_list = rules_view.get("sections") or []
    line_to_idx: dict[int, int] = {}
    for idx, sec in enumerate(sec_list):
        span = sec.get("span") or [0, 0]
        line_to_idx[_line_of_char(lines, int(span[0]))] = idx
    model_secs = parsed.get("sections") or []
    for ms in model_secs[:len(sec_list) * 2]:
        if not isinstance(ms, dict):
            continue
        try:
            line = int(ms.get("line") or 0)
        except (TypeError, ValueError):
            continue
        idx = line_to_idx.get(line)
        if idx is None:            # 行号漂移 ±1 再试一次
            idx = line_to_idx.get(line + 1) or line_to_idx.get(line - 1)
        if idx is None:
            dropped.append({"field": "sections", "label": f"L{line}", "reason": "section_not_found"})
            continue
        sec_text = rules_view.get("_text", "")[int(sec_list[idx]["span"][0]):
                                                int(sec_list[idx]["span"][1])]
        gist, why = (_verify_gist(ms.get("gist"), sec_text) if gist
                     else ("", ""))                      # 关掉 gist 时整段跳过
        if why == "gist_too_long":
            gist = _one_line(str(ms.get("gist") or ""), MAX_GIST_CHARS)
            why = ""
        if why:
            dropped.append({"field": "gist", "label": _one_line(
                str(ms.get("gist") or ""), 40), "reason": why})
            gist = ""
        scope = collect_scope_delta(ms.get("scope_delta"), lines, dropped)
        sec_span = list(sec_list[idx].get("span") or [])
        deictic = _verify_deictic(ms.get("deictic"), lines, offsets, sec_span, dropped)
        # 裸引用（没有书名号）转成正式的 references 条目：这样块头 `【外部文档】`
        # 与 `ref` tag 都能直接受益，不用在两条链上各写一套。
        bare: list[dict[str, Any]] = []
        for item in (ms.get("bare_refs") or [])[:4]:
            ok, why = _verify_item(item, lines)
            if why and why.startswith(("line_drift", "line_corrected")):
                why = ""
            if why or ok is None:
                dropped.append({"field": "bare_refs",
                                "label": _one_line(str((item or {}).get("label") or ""), 40),
                                "reason": why or "unverified"})
                continue
            span = _span_of(ok["line"], ok["quote"], offsets, lines)
            if not (sec_span and sec_span[0] <= span[0] < sec_span[1]):
                dropped.append({"field": "bare_refs", "label": ok["label"],
                                "reason": "outside_section"})
                continue
            title = ok["label"] if ok["label"].startswith("《") else f"《{ok['label']}》"
            bare.append({"title": title, "span": span, "line": ok["line"],
                         "source": "model"})
            out["references_model"].append(bare[-1])
        out["sections"].append({"idx": idx, "line": line, "gist": gist,
                               "scope_delta": scope,
                               "deictic": deictic, "bare_refs": bare})

    produced = (len(out["owners"]) + len(out["products"]) + len(out["teams"])
                + len(out["systems"]) + len(out["external_docs"])
                + len(out["definitions"]) + len(out["global_notes"])
                + len(out["sections"]) + (1 if title else 0))
    out["title_source"] = title_source
    out["stats"] = {
        "verified": produced,
        "dropped": len(dropped),
        "drop_rate": round(len(dropped) / max(1, produced + len(dropped)), 3),
        "dropped_items": dropped[:20],
        "notes": notes[:8],
    }
    return out


def collect_scope_delta(items: Any, lines: Sequence[str],
                        dropped: list[dict[str, str]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for item in (items or [])[:6]:
        ok, why = _verify_item(item, lines)
        if why and not why.startswith(("line_drift", "line_corrected")):
            dropped.append({"field": "scope_delta", "label": _one_line(
                str((item or {}).get("label") or ""), 40), "reason": why})
            continue
        if ok:
            kept.append(ok)
    return kept


# --------------------------------------------------------------------------- #
# 合并：规则视图（结构/区间）+ 模型视图（语义）
# --------------------------------------------------------------------------- #

def merge_view(rules_view: dict[str, Any], verified: dict[str, Any],
               meta: dict[str, Any]) -> dict[str, Any]:
    """保留规则视图的全部结构字段，把模型语义并进去。结构字段不许被模型覆盖。"""
    view = {k: v for k, v in rules_view.items() if not k.startswith("_")}
    model_secs = {s["idx"]: s for s in (verified.get("sections") or [])}
    sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(rules_view.get("sections") or []):
        s = dict(sec)
        m = model_secs.get(idx) or {}
        s["gist"] = m.get("gist") or ""
        s["scope_delta"] = m.get("scope_delta") or []
        s["deictic"] = m.get("deictic") or []
        s["bare_refs"] = m.get("bare_refs") or []
        sections.append(s)
    view["sections"] = sections

    if verified.get("title"):
        view["rule_title"] = view.get("title") or ""   # 规则猜的标题留档对比
        view["title"] = verified["title"]
    if verified.get("title_source"):
        view["title_source"] = verified["title_source"]
    view["owners"] = verified.get("owners") or []
    view["products"] = verified.get("products") or []
    view["teams"] = verified.get("teams") or []
    view["systems"] = verified.get("systems") or []
    view["external_docs"] = verified.get("external_docs") or []
    view["definitions_model"] = verified.get("definitions") or []
    view["global_notes"] = verified.get("global_notes") or []

    # 模型给的裸引用并进 `references`（规则扫《》的结果保留），块头与 `ref` tag 共用一份。
    refs = list(view.get("references") or [])
    seen = {(_squash(r.get("title") or ""), tuple(r.get("span") or [])) for r in refs}
    for r in verified.get("references_model") or []:
        key = (_squash(r["title"]), tuple(r.get("span") or []))
        if key not in seen:
            seen.add(key)
            refs.append(r)
    view["references"] = refs
    view["references_model"] = verified.get("references_model") or []

    view["schema_version"] = VIEW_MODEL_VERSION
    stats = dict(view.get("stats") or {})
    stats.update({
        "generated_by": "model",
        "model_calls": int(meta.get("calls") or 0),
        "view_model": {
            "version": VIEW_MODEL_VERSION,
            "prompt_version": meta.get("prompt_version"),
            "model": meta.get("model"),
            "mode": meta.get("mode"),              # full=全文直投 / skeleton=骨架回退
            "degraded": meta.get("degraded", ""),   # 非空 = 全文那次失败、退到骨架的原因
            "batches": meta.get("batches"),         # 全文分批数（骨架模式为 0）
            "payload_chars": meta.get("payload_chars"),
            "cache_hit": bool(meta.get("cache_hit")),
            "ms": meta.get("ms"),
            "usage": meta.get("usage"),
            "verification": verified.get("stats"),
        },
    })
    view["stats"] = stats
    return view


def build_model_view(rules_view: dict[str, Any], lines: Sequence[str],
                     judge: Any | None, *, mode: str = "full",
                     max_input: int = 160000, max_batches: int = 8,
                     hard_input: int = 250000, deadline: float = 420.0,
                     gist: bool = False,
                     ) -> tuple[dict[str, Any], str]:
    """投喂（默认**全文**） -> 模型 -> 校验 -> 合并。失败/不可用返回规则视图 + 原因。

    `mode="full"`：把全文逐行投给模型（指代消解需要上下文，骨架看不见指代对象）；
    超过 `max_input` 就按章节切成 ≤`max_batches` 批，**每批仍是该段的全文**，行号保持
    全篇一致，所以校验层一行都不用改。切不动就退回 `skeleton` 模式。
    """
    if judge is None or not getattr(judge, "available", lambda: False)():
        if not (rules_view.get("stats") or {}).get("generated_by"):
            rules_view = dict(rules_view, stats=dict(rules_view.get("stats") or {},
                                                     generated_by="rules_only",
                                                     model_calls=0))
        return rules_view, "judge_unavailable"

    mode = (mode or "full").lower()
    batches: list[tuple[int, int]] = []
    if mode == "full":
        batches = plan_batches(rules_view, lines, max_input=max_input,
                               max_batches=max_batches, hard_input=hard_input)
    if not batches:                       # skeleton 模式 / 全文切不动
        mode = "skeleton"
        payloads = [build_skeleton(rules_view, lines)]
        batches = [(0, 0)]
    else:
        parts = len(batches)
        payloads = [build_fulltext(rules_view, lines, start=a, end=b,
                                   part=i + 1, parts=parts)
                    for i, (a, b) in enumerate(batches)]

    parsed_parts: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    degraded = ""
    if deadline and hasattr(judge, "deadline_at"):
        judge.deadline_at = time.monotonic() + float(deadline)
    for payload in payloads:
        try:
            parsed, meta = judge.judge(payload)
        except ViewJudgeUnavailable as exc:
            if parsed_parts:                # 已完成的批次先保住，别整份丢掉
                degraded = f"partial({len(parsed_parts)}/{len(payloads)}): {str(exc)[:80]}"
                break
            if mode == "full":
                # 降级阶梯：全文 → 骨架 → 规则视图。全文 payload 大，代理偶发断连时
                # 骨架往往还能过去，至少保住标题/角色/大部分节。
                fallback = build_skeleton(rules_view, lines)
                try:
                    parsed, meta = judge.judge(fallback)
                except ViewJudgeUnavailable:
                    return rules_view, f"model_failed({str(exc)[:80]})"
                mode, payloads, batches = "skeleton", [fallback], [(0, 0)]
                degraded = str(exc)[:120]
                parsed_parts, metas = [parsed], [meta]
                break
            return rules_view, f"model_failed({str(exc)[:80]})"
        parsed_parts.append(parsed)
        metas.append(meta)

    # 分批结果合并：文档级字段只取第一批的非空值，节条目按行号去重累加
    merged_raw: dict[str, Any] = {}
    sections: list[dict[str, Any]] = []
    seen_lines: set[int] = set()
    for i, part in enumerate(parsed_parts):
        for key in ("title",):
            if i == 0 and part.get(key):
                merged_raw[key] = part[key]
        for key in ("owners", "products", "teams", "systems", "external_docs",
                    "definitions", "global_notes"):
            merged_raw.setdefault(key, [])
            merged_raw[key] = list(merged_raw[key]) + list(part.get(key) or [])
        for sec in part.get("sections") or []:
            line_no = int((sec or {}).get("line") or 0)
            if line_no and line_no in seen_lines:
                continue
            seen_lines.add(line_no)
            sections.append(sec)
    merged_raw["sections"] = sections

    verified = verify_view(merged_raw, lines, rules_view, gist=gist,
                           filename=str(rules_view.get("_filename") or ""))
    meta = dict(metas[0] if metas else {})
    meta["calls"] = sum(int((m or {}).get("calls") or 0) for m in metas)
    meta["mode"] = mode
    meta["degraded"] = degraded or ""                 # full→skeleton / 预算用尽时的原因
    meta["batches"] = len(batches) if mode == "full" else 0
    meta["payload_chars"] = sum(len(p) for p in payloads)
    view = merge_view(rules_view, verified, meta)
    view["stats"]["view_mode"] = mode
    view["stats"]["payload_chars"] = meta["payload_chars"]
    return view, ""


def view_sha(view: dict[str, Any]) -> str:
    """语义部分的指纹：同一份原文 + 同一 prompt + 同一模型应稳定复现。"""
    payload = {
        "title": view.get("title"),
        "owners": [i.get("label") for i in view.get("owners") or []],
        "products": [i.get("label") for i in view.get("products") or []],
        "teams": [i.get("label") for i in view.get("teams") or []],
        "systems": [i.get("label") for i in view.get("systems") or []],
        "external_docs": [i.get("label") for i in view.get("external_docs") or []],
        "sections": [[s.get("text"), s.get("gist")]
                     for s in view.get("sections") or []],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True)
                          .encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# chunk.tags 契约（我们定，KS 只透传）
# --------------------------------------------------------------------------- #

_CAPTION_BAD_TAIL = "。；，、,;."
# `、` **不算**句中标点：编号小标题（`2、执行/判断标准`）自带顿号。
# `，` `。` `；` 才是"这是一句话"的信号。
_CAPTION_SENTENCE_MARK = "。；;，,"


def _is_caption_like(text: str) -> bool:
    """像不像"小标题/表名"。`_captions_in()` 是启发式，会把编号规则行也收进来
    （实测 16 个 caption 里 7 个是整句规则，如 `4、操作停催后，需按照系统弹框的话术…。`）。
    规则行正文里本来就有，不该被当成块的小标题写进 tags。
    """
    # **按形状判，不按长度判**：实测有 30~60 字的正确表名（
    # `特殊产品减免办理说明中各产品减免额度对照表（20261106更）`）被 24 字上限丢掉，
    # 而整句规则行是因为"带句中标点/句末标点"才该排除的 —— 长度不是判据。
    t = text.strip()
    if not t:
        return False
    if t[-1] in _CAPTION_BAD_TAIL:
        return False
    return not any(ch in t for ch in _CAPTION_SENTENCE_MARK)


def rules_deictic(chunk_text: str, *, caption: str = "",
                  section: str = "") -> list[dict[str, str]]:
    """规则层的**确定性**指代落地（模型没开时的兜底）。

    只在"唯一且可验证"的情况下给：候选必须是**指代词之前就出现过**的块内小标题或所在
    章节标题。不猜、不推断 —— 落错了比没有更糟（下游会据此把规则挂到错的标题下）。
    """
    text = chunk_text or ""
    out: list[dict[str, str]] = []
    for word in DEICTIC_WORDS:
        pos = text.find(word)
        if pos < 0:
            continue
        candidates = [t for t in (caption, section) if str(t or "").strip()]
        before = [t for t in candidates if 0 <= text.find(t) < pos]
        if not before:
            continue                       # 前面没有任何可指对象 → 不给（不捏造）
        out.append({"label": word, "refers_to": before[0]})
        if len(out) >= 2:
            break
    return out


def tags_for_chunk(view: dict[str, Any], section: dict[str, Any] | None, *,
                  crumbs: Iterable[str] = (),
                  caption: str | None = None,
                  deictic: Sequence[dict[str, Any]] | None = None,
                  candidate: str = "") -> list[dict[str, str]]:
    """`kp_ctx v5` 词表。每条 ≤60 字、单行纯文本；缺什么就不写什么。"""
    # 版本标记如实反映"这份视图是谁产的"：模型没开就是 v3（rules_only），
    # 别在 tags 里谎称 v4 —— 下游要靠这个决定信不信 gist/role。
    version = str(view.get("schema_version") or VIEW_MODEL_VERSION)
    tags: list[dict[str, str]] = [{"type": "kp_ctx", "label": version}]
    # `doc`：**每块必带**的全局背景（文档名）。这是"这一块属于哪份文档"，不是块标题 ——
    # 块内的 `#` 是块级小标题（`三、注意事项`），跟文档标题不是一回事。标题为空时
    # 层层兜底（正文标题 → 文件名派生 → 原文件名），宁可用文件名也不留空。
    title = (view.get("title") or "").strip()
    if title:
        tags.append({"type": "doc", "label": _one_line(title)})
    # `doc_scope`：**每块必带**的全局背景（谁执行 + 系统 + 产品 + 团队）。
    # 数据来源两处并集：模型给的顶层 owners/systems/products/teams + 规则层抽的
    # `view["doc_scope"]`（teams/products/systems）—— 关掉模型时规则层也有这份信息，
    # 不该只在开模型时才可见。真的一个字都没抽到时也照实写"未标注"，让下游能区分
    # "没有适用面声明"和"字段丢了"。
    # 光秃秃的类别词、处置层级、版本标记都不是"名字"。实测模型会把 `升级二线`
    # 里那个 `二线` 当成团队写进 teams，而 quote 校验拦不住（原文里确实有"二线"）——
    # 所以必须在这里按**词性**拦一次，不能只靠 quote 比对。
    generic = {"系统", "产品", "团队", "执行", "系统名", "产品名", "团队名",
               "一线", "二线", "三线", "四线", "一线版", "二线版", "上挂版", "版"}
    scope_pairs: list[tuple[str, str]] = [("owners", "执行"), ("systems", "系统"),
                                          ("products", "产品"), ("teams", "团队")]
    buckets: dict[str, list[str]] = {p: [] for _, p in scope_pairs}
    rules_scope = view.get("doc_scope") if isinstance(view.get("doc_scope"), dict) else {}
    for key, prefix in scope_pairs:
        vals = [str(i.get("label")).strip() for i in (view.get(key) or [])
                if isinstance(i, dict) and i.get("label")]
        vals += [str(v).strip() for v in (rules_scope.get(key) or []) if str(v).strip()]
        # 光秃秃的类别词不是名字（`系统：系统、APP` 里第一个 `系统` 是模型/正则的噪音）
        vals = [v for v in vals if v not in generic]
        buckets[prefix] = list(dict.fromkeys([v for v in vals if v]))
    seen: set[str] = set()                     # 跨类别去重（模型常把同一批团队写进 owners 和 teams）
    scope_bits: list[str] = []
    for _, prefix in scope_pairs:
        vals = [v for v in buckets[prefix] if _squash(v) not in seen]
        for v in vals:
            seen.add(_squash(v))
        if vals:
            scope_bits.append(f"{prefix}：" + "、".join(vals))
    # **不截断、不限长**：`doc_scope` 的功能性就是一条说全"谁执行 + 管谁 + 涉及系统"，
    # 截断会直接丢团队或产品（实测 5 个团队 + 2 个系统 + 2 个产品曾被 90 字上限砍掉）。
    tags.append({"type": "doc_scope",
                 "label": _one_line("；".join(scope_bits)) if scope_bits else "未标注"})

    crumb_list = [c for c in crumbs if c and c.strip()]
    path = " > ".join(crumb_list)
    # 面包屑第一项常常就是文档标题，重复了就不要
    if title and crumb_list and crumb_list[0].strip() == title:
        crumb_list = crumb_list[1:]
        path = " > ".join(crumb_list)
    if path:
        tags.append({"type": "path", "label": _one_line(path)})
    # `block` 装的是**本块所属的小标题/表名**（`caption`），不是面包屑末级：
    # 之前那版把 `crumb_list[-1]` 又抄一遍，`path` 尾巴里已经有了 —— 重复，而且
    # 真正会丢的是 caption：裸表块的"这张表叫什么"常常写在上一块（16 个有 caption
    # 的块里 `path` 全都不含它，还有 3 块连正文里都没有）。
    cap_raw = str(caption or "").strip()
    cap = _squash(cap_raw)
    tail = _squash(crumb_list[-1]) if crumb_list else ""
    if cap and cap != tail and _is_caption_like(cap_raw):
        tags.append({"type": "block", "label": _one_line(cap_raw)})

    sec = section or {}
    # gist 已下线（2026-11-27）：节级摘要不消费、不进 tags。即便有人把
    # `KPF_VIEW_GIST` 打开，这里也不再落 tag —— 出口只有一处，堵这里就断根。
    # P0 不放 `scope`：实测模型会把本节规则句当"范围"提出来（`客户未提及催收问题，坐席
    # 不能主动引导…`），进了 tags 就是噪音；范围仍留在视图里（`scope_delta`），等 P1
    # 有了"范围 vs 规则"的判别再上 tags。
    # **不放 `ref`**：书名在同块正文里逐字可见（实测 24/24 条 tag 的书名正文都有），
    # tag 对"理解这一块"零增量；真正的引用关系走结构化字段
    # 也不再出 `chunks[].refs` / `doc_view.references`（这两个结构化出口已删除，
    # 引用关系交给下游的引用型知识模态）。

    # 指代按**字符区间**给（调用方已经按块筛过），不按 section 给 —— 块起点常落在
    # 上一节的标题上，而 `上述…` 在块的后半段。
    for d in list(deictic if deictic is not None else (sec.get("deictic") or []))[:2]:
        if d.get("refers_to"):
            tags.append({"type": "deictic",
                         "label": _one_line(f"{d['label']} → {d['refers_to']}")})
    if candidate:
        tags.append({"type": "kp", "label": _one_line(candidate)})
    return [t for t in tags if t["label"]]