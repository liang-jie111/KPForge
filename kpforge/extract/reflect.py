"""反思补充 Agent（有界）：让模型**自己去看缺口、自己决定补哪条**，不是第二轮硬抽。

为什么不是"再抽一遍"：第二轮整块重抽会把首轮结果重写一遍（重复、互相矛盾、成本翻倍）。
这里给模型的是**首轮结果 + 缺口地图 + 一组只读工具**，它每轮只能做一件事（看某段、
查重、加一条、改一条、合并、放弃），**每一件都必须过裁判层**。

五条护栏（本模块自己实现，不靠调用方记得）：
  1. 预算硬杀：`max_turns` / `max_tool_calls` 用尽立刻停（不是"再给一轮"）
  2. no_progress 终止：连续 2 轮没有任何**被接受**的改动就停
  3. 出口裁定：`add/edit` 全部走 `check_content` + `build_line_spans` + 查重
  4. 增长比：新增 ≤ `floor(base_count × max_growth_ratio)`，超了**当场拒**（让模型看见）
  5. 全轨迹落盘：每轮原始决策与工具结果都进 trace（可复盘、可回放）
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .modalities import check_content, describe, repair_hint
from .referee import (DEFAULT_MAX_GROWTH_RATIO, build_line_spans, containment_ratio,
                      count_lines, normalize)

_READ_ONLY = ("scan_elements", "read_range", "lookup_view", "segment_check",
              "find_similar")

# 动作协议：**每轮只输出一个 JSON 对象**。不用 function calling，是为了让 Bedrock 与本地
# vLLM 两条后端走同一套决策格式（两边的 tool-use 报文不一样，各写一遍必然漂移）。
ACTION_SPEC = """\
每轮只输出**一个** JSON 对象（不要数组、不要解释文字），从下面挑一个动作：

- {"action":"scan_elements"}                    看本块的元素清单与**未引用行**（缺口地图）
- {"action":"read_range","start":3,"end":9}     读本块第 3~9 行（块内行号）
- {"action":"lookup_view","field":"doc_scope"}  查全文视图字段（doc/doc_scope/path/sections…）
- {"action":"segment_check","modality":"rule/decision","content":"…"}  校验某段内容是否合该模态模板
- {"action":"find_similar","text":"…"}          查这段内容是否与已有知识点重复
- {"action":"add_kp","atom":{...}}              新增一条（字段同首轮：modality/summary/content/confidence/source_lines）
- {"action":"edit_kp","index":0,"patch":{...}}  改第 0 条（可改 summary/modality/content/confidence/source_lines）
- {"action":"merge_kp","indices":[0,2]}         把第 2 条并进第 0 条（同模态，行号取并集）
- {"action":"exclude","indices":[1],"reason":"…"}  删掉某条（并写明为什么，便于复盘）
- {"action":"done","reason":"…"}                结束

规则：
1. **先看缺口再动手**：`scan_elements` 给出的"未引用行"是首要线索，`rule_triggers` /
   `tables` / `numbers` / `references` 命中的行**至少要用 `read_range` 看过一眼再决定**。
   看完确实不需要补，才 `done` 并说明理由。
2. **没被引用不等于必须补**：标题、空行、引言、过渡句、格式说明不需要单独成条。
3. 每条新增/修改都必须有块内行号（source_lines），且 `content` **严格按模态模板**：
   `rule/decision` 必须是 `规则:` + `前提:` + (`结论:` 或 `分支:`) + `例外:`，
   写成一句自然语言会被判据拒收（这不是挑剔，是下游按模板解析）。
4. 新增条数有上限（首轮 × 0.5，至少 1 条），超了会被拒；被拒后不要硬试同一条。
5. 同一个读取动作**重复调用只会回放上一轮结果**（不重算）：复读不算进展。
6. **读完就要做决定**：有缺口就 `add_kp`（或 `edit_kp` 补全已有条目的行号/内容），
   判断确实不需要补就 `done` 并写清理由。同一段反复读只会得到"已读过"的回放。
7. `done` 时如果还有候选缺口，理由里要**逐条点到行号**（例：L7 已被现有条目覆盖），
   否则会被退回（`gaps_not_judged`）。
8. 除了 `done`，任何动作做完就继续下一轮；连续两轮既没新信息也没改动会自动结束。
"""


@dataclass
class ReflectSession:
    """一次反思会话：持有块、当前知识点集合与全部计数。"""

    chunk: dict[str, Any]
    atoms: list[dict[str, Any]]
    doc_view: dict[str, Any] = field(default_factory=dict)
    max_turns: int = 5
    max_tool_calls: int = 10
    base_count: int = 0
    max_growth_ratio: float = DEFAULT_MAX_GROWTH_RATIO
    trace: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    tool_calls: int = 0
    accepted: int = 0                 # 被接受的改动次数（新增/修改/合并/删除）
    new_atoms: int = 0                # 新增成功条数（增长比只算这个）
    no_progress_streak: int = 0
    stop_reason: str = ""
    origin: list[dict[str, Any]] = field(default_factory=list)
    # 已读过的只读动作指纹 → 结果。**跨轮记忆**：扫过 A、读过 B、再扫 A 仍是复读。
    # 只记上一轮是不够的（实测模型会 scan→read→scan→read 打转，白烧四轮）。
    _read_memo: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.chunk_text = str(self.chunk.get("content") or "")
        self.n_lines = count_lines(self.chunk_text)
        self.chunk_id = str(self.chunk.get("chunk_id") or "chunk")
        self.lines = self.chunk_text.split("\n")
        self.origin = [dict(a) for a in self.atoms]

    # ---------------------------------------------------------------- 只读 --
    def read_range(self, start: Any, end: Any) -> dict[str, Any]:
        try:
            s, e = int(start), int(end)
        except (TypeError, ValueError):
            return {"ok": False, "error": "start/end 必须是整数"}
        s, e = max(1, s), min(self.n_lines, e)
        if e < s:
            return {"ok": False, "error": f"行号越界（本块共 {self.n_lines} 行）"}
        body = "\n".join(f"{i}| {self.lines[i - 1]}" for i in range(s, e + 1))
        return {"ok": True, "start": s, "end": e, "text": body}

    def lookup_view(self, field_name: Any) -> dict[str, Any]:
        key = str(field_name or "").strip()
        if not self.doc_view:
            return {"ok": False, "error": "没有全文视图（doc_view 为空）"}
        if key and key not in self.doc_view:
            return {"ok": False, "error": f"视图没有字段 {key!r}",
                    "keys": sorted(k for k in self.doc_view if not k.startswith("_"))}
        return {"ok": True, "field": key,
                "value": self.doc_view.get(key) if key else
                {k: v for k, v in self.doc_view.items() if not k.startswith("_")}}

    def scan_elements(self) -> dict[str, Any]:
        """元素清单 + 缺口地图。**确定性**：不猜、不判断该不该补。"""
        covered: set[int] = set()
        for atom in self.atoms:
            for span in atom.get("source_line_spans") or []:
                covered.update(range(int(span["start"]), int(span["end"]) + 1))
        gaps: list[str] = []
        run: list[int] = []
        for i in range(1, self.n_lines + 1):
            if i not in covered:
                run.append(i)
            elif run:
                gaps.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
                run = []
        if run:
            gaps.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))

        def hits(pattern: re.Pattern[str]) -> list[int]:
            return [i for i, line in enumerate(self.lines, 1)
                    if pattern.search(line)]

        return {
            "ok": True, "chunk_lines": self.n_lines,
            "atoms": len(self.atoms),
            "covered_lines": len(covered),
            "unreferenced_ranges": gaps,
            "tables": hits(re.compile(r"^\s*\|")),
            "flow_marks": hits(re.compile(r"flowchart|stateDiagram|-->")),
            "rule_triggers": hits(re.compile(r"(若|如果|则|需|应|须|不得|禁止)")),
            "enumerations": hits(re.compile(r"^(?:\s*[-*、]|\s*\d+[、.])")),
            "references": [{"line": i, "text": m.group(0)}
                           for i, line in enumerate(self.lines, 1)
                           for m in [re.search(r"《[^》]{1,40}》", line)] if m],
            "numbers": hits(re.compile(r"(D\+\d|\d+ ?(天|小时|元|万元|%|次))")),
        }

    def candidate_gaps(self) -> list[dict[str, Any]]:
        """**规则枚举**出来的候选缺口：没被引用 + 有元素的信号行。

        为什么不让模型自己去找：实测（8 块 32 轮）开放式提问下模型只 scan+read 然后 done，
        补充率 0/8 —— 它不是判断错了，是没人给它一份"待判断清单"。这里把
        「未引用 且 命中规则/表格/数字/引用」的行摊开给它，每行一件事，判断权仍在模型。
        """
        el = self.scan_elements()
        signals: dict[int, str] = {}
        for line in el["rule_triggers"]:
            signals.setdefault(line, "规则触发词（若/则/需/应…）")
        for line in el["tables"]:
            signals.setdefault(line, "表格行")
        for line in el["numbers"]:
            signals.setdefault(line, "含时限/金额/数量")
        for ref in el["references"]:
            signals.setdefault(int(ref["line"]), "引用了其他流程/制度")
        covered: set[int] = set()
        for atom in self.atoms:
            for span in atom.get("source_line_spans") or []:
                covered.update(range(int(span["start"]), int(span["end"]) + 1))
        out: list[dict[str, Any]] = []
        for line in sorted(signals):
            if line in covered:
                continue
            text = self.lines[line - 1].strip() if line - 1 < len(self.lines) else ""
            if len(text) < 6:                       # 空行、纯符号行不算缺口
                continue
            out.append({"line": line, "why": signals[line],
                        "text": text[:90]})
        return out[:8]                              # 一次最多摊 8 条，别把判断变成扫读

    def segment_check(self, modality: Any, content: Any) -> dict[str, Any]:
        ok, why = check_content(modality, content)
        return {"ok": bool(ok), "reason": why,
                "shape_hint": describe().get(str(modality), "") if not ok else ""}

    def find_similar(self, text: Any) -> dict[str, Any]:
        body = str(text or "")
        rows = []
        for i, atom in enumerate(self.atoms):
            ratio = containment_ratio(str(atom.get("content") or ""), body)
            if ratio >= 0.9:
                rows.append({"index": i, "summary": str(atom.get("summary") or "")[:40],
                             "ratio": round(ratio, 3)})
        return {"ok": True, "duplicates": rows, "threshold": 0.9}

    # ---------------------------------------------------------------- 写 --
    def _ceiling(self) -> int:
        """反思允许新增的条数上限。

        `floor` 保证不越过比例线；但**首轮只有 1~2 条的小块**按 floor 会得到 0，
        等于"反思一律不许补"—— 那不是防失控，是把小块的缺口锁死。所以下限取 1：
        有首轮结果就至少给一次补充机会。
        """
        import math

        if not self.base_count:
            return 0                      # 没有首轮结果：不做增长比限制
        return max(1, int(math.floor(float(self.base_count) * float(self.max_growth_ratio))))

    def add_kp(self, atom: Any) -> dict[str, Any]:
        if not isinstance(atom, dict):
            return {"accepted": False, "reason": "atom_not_object"}
        if self.base_count and self.new_atoms >= self._ceiling():
            return {"accepted": False, "reason": "growth_cap",
                    "hint": f"新增上限 {self._ceiling()} 条已达上限"}
        ok, why = check_content(atom.get("modality"), atom.get("content"))
        if not ok:
            return {"accepted": False, "reason": why}
        spans, quality, why2 = build_line_spans(atom.get("source_lines"),
                                                self.n_lines, self.chunk_id)
        if why2:
            return {"accepted": False, "reason": why2}
        body = str(atom.get("content") or "")
        dup = next((i for i, a in enumerate(self.atoms)
                    if containment_ratio(str(a.get("content") or ""), body) >= 0.9), None)
        if dup is not None:
            return {"accepted": False, "reason": "duplicate", "duplicate_of": dup}
        summary = normalize(atom.get("summary")) or normalize(body)[:20]
        self.atoms.append({
            "modality": atom.get("modality"), "summary": summary, "content": body,
            "confidence": float(atom.get("confidence") or 0.0),
            "source_line_spans": spans, "source_line_quality": quality,
            "_content_sha": "", "_summary_auto": False, "_edges": set(), "_new_edges": 0,
        })
        self.new_atoms += 1
        return {"accepted": True, "index": len(self.atoms) - 1}

    def edit_kp(self, index: Any, patch: Any) -> dict[str, Any]:
        try:
            i = int(index)
        except (TypeError, ValueError):
            return {"accepted": False, "reason": "index_not_int"}
        if not 0 <= i < len(self.atoms):
            return {"accepted": False, "reason": "index_out_of_range"}
        if not isinstance(patch, dict):
            return {"accepted": False, "reason": "patch_not_object"}
        cand = dict(self.atoms[i], **{k: patch[k] for k in
                                      ("summary", "modality", "content", "confidence")})
        if "source_lines" in patch:
            spans, quality, why = build_line_spans(patch["source_lines"],
                                                   self.n_lines, self.chunk_id)
            if why:
                return {"accepted": False, "reason": why}
            cand["source_line_spans"], cand["source_line_quality"] = spans, quality
        ok, why = check_content(cand.get("modality"), cand.get("content"))
        if not ok:
            return {"accepted": False, "reason": why}
        self.atoms[i] = cand
        return {"accepted": True, "index": i}

    def merge_kp(self, indices: Any) -> dict[str, Any]:
        try:
            idx = [int(x) for x in list(indices or [])]
        except (TypeError, ValueError):
            return {"accepted": False, "reason": "indices_not_int"}
        idx = sorted(set(i for i in idx if 0 <= i < len(self.atoms)))
        if len(idx) < 2:
            return {"accepted": False, "reason": "need_two_indices"}
        head = self.atoms[idx[0]]
        if any(self.atoms[i].get("modality") != head.get("modality") for i in idx[1:]):
            return {"accepted": False, "reason": "modality_mismatch"}
        spans = list(head.get("source_line_spans") or [])
        for i in idx[1:]:
            spans.extend(self.atoms[i].get("source_line_spans") or [])
        merged: list[dict[str, Any]] = []
        for span in spans:
            if merged and span["start"] <= merged[-1]["end"] + 1:
                merged[-1]["end"] = max(merged[-1]["end"], span["end"])
            else:
                merged.append(dict(span))
        head["source_line_spans"] = merged[:3] if len(merged) > 3 else merged
        for i in reversed(idx[1:]):
            self.atoms.pop(i)
        return {"accepted": True, "kept_index": idx[0], "merged": len(idx) - 1}

    def exclude(self, indices: Any, reason: Any = "") -> dict[str, Any]:
        try:
            idx = sorted({int(x) for x in list(indices or [])}, reverse=True)
        except (TypeError, ValueError):
            return {"accepted": False, "reason": "indices_not_int"}
        idx = [i for i in idx if 0 <= i < len(self.atoms)]
        if not idx:
            return {"accepted": False, "reason": "index_out_of_range"}
        removed = [self.atoms.pop(i) for i in idx]
        return {"accepted": True, "removed": [str(r.get("summary") or "")[:30]
                                              for r in removed],
                "reason": str(reason or "")}

    def view_atoms(self) -> list[dict[str, Any]]:
        return [{"index": i, "modality": a.get("modality"),
                 "summary": str(a.get("summary") or "")[:60],
                 "lines": [[s["start"], s["end"]] for s in a.get("source_line_spans") or []],
                 "content_head": str(a.get("content") or "").replace("\n", " ")[:70]}
                for i, a in enumerate(self.atoms)]

    # ------------------------------------------------------------- 分发 --
    def dispatch(self, action: dict[str, Any]) -> dict[str, Any]:
        name = str(action.get("action") or "").strip()
        if name == "done":
            # 有候选缺口时，"收工"必须先逐条表态：理由里要点到每一条的行号。
            # 否则模型 scan 一遍就 done，缺口从头到尾没人看（实测就是这么发生的）。
            pending = [g for g in self.candidate_gaps()
                       if str(g["line"]) not in str(action.get("reason") or "")]
            if pending:
                return {"ok": False, "reason": "gaps_not_judged",
                        "pending": [f"L{g['line']} {g['text'][:40]}" for g in pending],
                        "hint": "逐条给出判断：需要补就 add_kp，不需要就在 done 理由里"
                                "点到该行号并说明为什么不用补"}
            return {"ok": True, "done": True}
        # 只读动作重复：回放上一轮结果（不花 token、也不让模型靠"复读"打发轮数）
        sig = json.dumps({"t": name, **{k: v for k, v in action.items() if k != "action"}},
                         ensure_ascii=False, sort_keys=True, default=str)
        if name in _READ_ONLY and sig in self._read_memo:
            return dict(self._read_memo[sig], same_as_last=True,
                        note="这个读取你之前已经做过，结果同上；请直接动手"
                             "（add_kp / edit_kp / merge_kp / exclude / done）")
        self.tool_calls += 1
        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "scan_elements": self.scan_elements,
            "read_range": lambda: self.read_range(action.get("start"), action.get("end")),
            "lookup_view": lambda: self.lookup_view(action.get("field")),
            "segment_check": lambda: self.segment_check(action.get("modality"),
                                                        action.get("content")),
            "find_similar": lambda: self.find_similar(action.get("text")),
            "add_kp": lambda: self.add_kp(action.get("atom")),
            "edit_kp": lambda: self.edit_kp(action.get("index"), action.get("patch")),
            "merge_kp": lambda: self.merge_kp(action.get("indices")),
            "exclude": lambda: self.exclude(action.get("indices"), action.get("reason")),
            "done": lambda: {"ok": True, "done": True},
        }
        fn = handlers.get(name)
        if fn is None:
            return {"ok": False, "error": f"未知动作 {name!r}",
                    "available": sorted(handlers)}
        try:
            out = dict(fn())
        except Exception as exc:                              # noqa: BLE001 工具不能炸掉循环
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        out.setdefault("ok", bool(out.get("accepted", True)))
        if name in _READ_ONLY and out.get("ok"):
            self._read_memo[sig] = out
        return out


# --------------------------------------------------------------------------- #
# 决策解析与主循环
# --------------------------------------------------------------------------- #

_ACTION_KEYS = ("action",)


def parse_action(raw: str) -> tuple[dict[str, Any], str]:
    """从模型输出里取出**一个**动作对象。容忍围栏/前后话/多个对象（只取第一个）。"""
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```+\s*(?:json)?", "", text).replace("```", "").strip()
    start = text.find("{")
    if start < 0:
        return {}, "no_json"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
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
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[start:i + 1]
                try:
                    obj = json.loads(blob, strict=False)
                except ValueError:
                    try:
                        import json_repair

                        obj = json_repair.loads(blob)
                    except Exception:                         # noqa: BLE001
                        return {}, "json_unparsable"
                if isinstance(obj, dict) and obj.get("action"):
                    return obj, ""
                if isinstance(obj, dict) and obj.get("tool"):
                    obj = dict(obj, action=obj["tool"])
                    return obj, ""
                return {}, "no_action"
    # 扫描失败（例如模型多打了一个引号 `"end":2"`，字符串永不闭合）：还原文重试一次。
    # 这类输出**语义完全可读**，直接判死会让反思白白损失一轮（实测发生率不低）。
    salvaged = _salvage(text[start:])
    if salvaged:
        return salvaged, ""
    return {}, "json_truncated"


def _salvage(blob: str) -> dict[str, Any]:
    """把"几乎合法"的动作对象救回来：先直接解析，再 json_repair，最后逐字回退尾部。"""
    for cand in (blob, blob[: blob.rfind("}") + 1] if "}" in blob else blob):
        for fn in (_try_json, _try_repair):
            obj = fn(cand)
            if isinstance(obj, dict) and obj.get("action"):
                return obj
    head = blob[: 200]
    for cut in range(1, min(24, len(head))):
        obj = _try_repair(head[:-cut])
        if isinstance(obj, dict) and obj.get("action"):
            return obj
    return {}


def _try_json(text: str) -> Any:
    try:
        return json.loads(text, strict=False)
    except ValueError:
        return None


def _try_repair(text: str) -> Any:
    try:
        import json_repair

        return json_repair.loads(text)
    except Exception:                                     # noqa: BLE001
        return None


def build_turn_prompt(session: ReflectSession, last: dict[str, Any] | None) -> str:
    ctx_lines = []
    for kind, key in (("doc", "doc"), ("doc_scope", "doc_scope"),
                      ("path", "path"), ("block", "block")):
        label = session_tag(session.chunk, kind)
        if label:
            ctx_lines.append(f"- {key}: {label}")
    body = "\n".join(f"{i}| {line}" for i, line in enumerate(session.lines, 1))
    atoms = json.dumps(session.view_atoms(), ensure_ascii=False)
    hint_block, tail = "", ""
    if last:
        reason = str((last.get("result") or {}).get("reason") or "")
        if reason.startswith("shape_") or reason == "duplicate":
            modality = ((last.get("action") or {}).get("atom") or {}).get("modality") \
                or ((last.get("action") or {}).get("patch") or {}).get("modality") or ""
            hint = repair_hint(str(modality)) if reason.startswith("shape_") else ""
            hint_block = ("# 上一轮被拒，请修复\n" + f"拒收原因：{reason}\n" + hint
                          + "要么按上面的写法重写后再提交，要么放弃这条换别的动作"
                            "（不要原样重发）。\n\n")
    if last:
        tail = ("# 上一轮动作与结果\n"
                + json.dumps({"action": last.get("action"),
                              "result": last.get("result")}, ensure_ascii=False)[:1400]
                + "\n")
    gaps = session.candidate_gaps()
    gap_block = ""
    if gaps:
        gap_block = ("# 候选缺口（规则枚举，**逐条判断**：该补就 add_kp，不补就说明理由）\n"
                     + "\n".join(f"- L{g['line']} [{g['why']}] {g['text']}" for g in gaps)
                     + "\n\n")
    else:
        gap_block = "# 候选缺口\n（规则没枚举出候选缺口；若你仍发现遗漏，可直接 add_kp）\n\n"
    return (("# 块级语境\n" + ("\n".join(ctx_lines) or "- doc: 未提供") + "\n\n")
            + f"# 本块正文（块内行号 1~{session.n_lines}）\n{body}\n\n"
            + f"# 当前知识点（共 {len(session.atoms)} 条，index 从 0 起）\n{atoms}\n\n"
            + gap_block
            + f"# 预算\n已用轮数 {session.turns}/{session.max_turns}，"
              f"已用工具 {session.tool_calls}/{session.max_tool_calls}，"
              f"新增额度剩余 {max(0, session._ceiling() - session.new_atoms)}\n\n"
            + hint_block + tail
            + "请给出下一个动作（只输出一个 JSON 对象）。")


def session_tag(chunk: dict[str, Any], kind: str) -> str:
    for item in chunk.get("tags") or []:
        if str(item.get("type")) == kind:
            return str(item.get("label") or "")
    return ""


def reflect_chunk(ctx: Any, chunk: dict[str, Any], atoms: list[dict[str, Any]], *,
                  doc_view: dict[str, Any] | None = None,
                  max_turns: int = 5, max_tool_calls: int = 10,
                  max_growth_ratio: float = DEFAULT_MAX_GROWTH_RATIO,
                  endpoint: str = "", max_tokens: int = 2048,
                  trace_path: str | Path | None = None,
                  decide: Callable[[str, str], str] | None = None,
                  session: ReflectSession | None = None) -> dict[str, Any]:
    """跑一个有界反思会话。返回最终知识点集合与全部计数（**不做静默修补**）。

    `decide(system, user) -> 原始文本` 可注入（测试用脚本化决策）；不给就真调模型。
    """
    from .runner import chat_raw

    sess = session or ReflectSession(
        chunk=chunk, atoms=[dict(a) for a in (atoms or [])],
        doc_view=dict(doc_view or {}), max_turns=int(max_turns),
        max_tool_calls=int(max_tool_calls), base_count=len(atoms or []),
        max_growth_ratio=float(max_growth_ratio))
    system = "# 角色\n你是知识点反思 Agent：首轮结果已给你，你的任务是**找漏不找多**。\n\n" + ACTION_SPEC
    last: dict[str, Any] | None = None
    cost_total: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
    while sess.turns < sess.max_turns and sess.tool_calls < sess.max_tool_calls:
        sess.turns += 1
        prompt = build_turn_prompt(sess, last)
        started = time.time()
        try:
            if decide is not None:
                raw = decide(system, prompt)
                cost: dict[str, Any] = {}
            else:
                raw, cost = chat_raw(ctx, system, prompt, endpoint=endpoint,
                                     max_tokens=max_tokens)
            for key in cost_total:
                cost_total[key] += int(cost.get(key) or 0)
        except Exception as exc:                              # noqa: BLE001 模型挂了不该吞掉结果
            sess.trace.append({"turn": sess.turns, "error": f"{type(exc).__name__}: {exc}"})
            sess.stop_reason = "model_error"
            break
        action, err = parse_action(raw)
        if err:
            entry = {"turn": sess.turns, "action": None, "error": err,
                     "raw": str(raw)[:600]}
            sess.trace.append(entry)
            last = {"action": {"action": "?"}, "result": {"ok": False, "error": err}}
            sess.no_progress_streak += 1
            if sess.no_progress_streak >= 2:
                sess.stop_reason = "no_progress"
                break
            continue
        result = sess.dispatch(action)
        accepted = bool(result.get("accepted"))
        # 无进展的定义要精确：**没拿到新信息、也没改动**才算。
        # 读到了新内容（不是复读）是进展 —— 否则 scan→read→（还没动手）就被判死，
        # 反思根本走不到 add_kp。纯粹的"复读 / 解析失败 / 改动被拒"才计 idle。
        gained = bool(result.get("ok")) and not result.get("same_as_last")
        idle = not accepted and not gained
        sess.trace.append({"turn": sess.turns, "action": action, "result": result,
                           "accepted": accepted, "idle": idle,
                           "ms": int((time.time() - started) * 1000)})
        last = {"action": action, "result": result}
        if result.get("done"):             # 只有**通过校验的** done 才算结束
            sess.stop_reason = "done"
            break
        if accepted:
            sess.accepted += 1
            sess.no_progress_streak = 0
        elif idle:
            sess.no_progress_streak += 1
            if sess.no_progress_streak >= 2:
                sess.stop_reason = "no_progress"
                break
        else:
            sess.no_progress_streak = 0      # 读到新东西：把 idle 计数清零
    if not sess.stop_reason:
        sess.stop_reason = ("max_turns" if sess.turns >= sess.max_turns
                            else "max_tool_calls")

    if trace_path:
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for entry in sess.trace:
                fh.write(json.dumps(dict(entry, chunk_id=sess.chunk_id),
                                    ensure_ascii=False, default=str) + "\n")

    return {
        "chunk_id": sess.chunk_id,
        "atoms": sess.atoms,
        "added": sess.new_atoms,
        "edited": sum(1 for t in sess.trace
                      if (t.get("action") or {}).get("action") == "edit_kp"
                      and t.get("accepted")),
        "merged": sum(1 for t in sess.trace
                      if (t.get("action") or {}).get("action") == "merge_kp"
                      and t.get("accepted")),
        "excluded": sum(len((t.get("result") or {}).get("removed") or [])
                        for t in sess.trace
                        if (t.get("action") or {}).get("action") == "exclude"
                        and t.get("accepted")),
        "turns": sess.turns, "tool_calls": sess.tool_calls,
        "stop_reason": sess.stop_reason,
        "growth_ceiling": sess._ceiling(),
        "cost": cost_total,
        "trace": sess.trace,
    }