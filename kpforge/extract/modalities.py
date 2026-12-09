"""知识点模态（**与 knowledge_system v7 严格一致**，KPForge 不定义自己的类型空间）。

为什么必须一致：知识点最终写进的是 KS 的 `atoms` 索引，`modality` 是 keyword 字段，
检索/建图/前端都按这 8 个值分支。KPForge 自建抽取站点只换**流程**（两轮 → agent），
不换**模态枚举**，也不换 ES 结构 —— 否则同一批知识点在库里有两套口径。

`content` 的形态也是 KS v7 定死的（首行前缀 + 固定结构），本模块只做**形校验**：
前缀/结构对不上就是 modality 选错，拒收（由反思 agent 重新判模态）。
"""

from __future__ import annotations

import re
from typing import Any

# 与 KS `src/extractor/models.py` 的 `ModalityType` 逐字对齐：
# v7 起业务模态 7 → 8（新增 network/graph）。
MODALITIES: tuple[str, ...] = (
    "concept/fact",
    "entity/attribute",
    "list/set",
    "hierarchy/tree",
    "process/state",
    "rule/decision",
    "table/matrix",
    "network/graph",
)

# KS 里还有 4 个特殊值：它们不是"抽出来的业务模态"，是下游的标记/降级值，
# KPForge 抽取**不得输出**（输出 `unknown` 等于自认抽不明白，应当拒收重来）。
SPECIAL_MODALITIES: tuple[str, ...] = ("artificial", "unknown", "atomic", "composite")

# 口径版本：与 KS prompts/v7 一致；模态枚举一旦变动，这个版本必须跟着变。
MODALITY_VERSION = "kp.modality.v7"

# content 的形态判据（全部来自 KS v7 的模板首行/结构要求）
_FLOW = ("flowchart TD", "stateDiagram-v2")
_TABLE_SEP = re.compile(r"^\|\s*[:\-]{3,}")
_EDGE_START = re.compile(r"^-\s*起点\s*[:：]")


def is_modality(value: Any) -> bool:
    return isinstance(value, str) and value in MODALITIES


def check_content(modality: Any, content: Any) -> tuple[bool, str]:
    """**唯一的形校验入口**：模态是否合法 + `content` 形态是否符合该模态模板。

    不在这里做语义判断（"这条规则对不对"归反思 agent），只回答"形状对不对"。
    未知模态也在这一层拦下，避免调用方再自己判断一遍（重复判定最容易口径漂移）。
    """
    if not is_modality(modality):
        return False, "modality_unknown"
    text = str(content or "")
    body = text.strip("\n")
    if not body.strip():
        return False, "content_empty"
    first = body.split("\n")[0].strip()

    if modality == "concept/fact":
        # 纯自然语言断言：不得使用任何结构符号/前缀
        if first.startswith(("实体:", "集合:", "关系:", "关系图:", "规则:", "表名:")):
            return False, "shape_structure_prefix_on_concept"
        if any(b.strip().startswith("|") for b in body.split("\n")):
            return False, "shape_table_on_concept"
        return True, ""

    if modality == "entity/attribute":
        if not first.startswith("实体:"):
            return False, "shape_missing_实体"
        if not any(b.strip().startswith("- ") for b in body.split("\n")[1:]):
            return False, "shape_missing_属性行"
        return True, ""

    if modality == "list/set":
        if not any(b.strip().startswith("- ") for b in body.split("\n")):
            return False, "shape_missing_列举行"
        return True, ""

    if modality == "hierarchy/tree":
        if not first.startswith("关系:"):
            return False, "shape_missing_关系行"
        return True, ""

    if modality == "process/state":
        if not any(first.startswith(p) for p in _FLOW):
            return False, "shape_missing_流程图首行"
        return True, ""

    if modality == "rule/decision":
        if not first.startswith("规则:"):
            return False, "shape_missing_规则行"
        # 光有"规则:"这一行不算规则 —— 规则得写清"什么条件下做什么"。
        # KS v7 允许两种合法形态：`前提 + 结论 + 例外`，或 `前提 + 分支(当/则) + 例外`；
        # 实测 10/10 条真实输出都落在其中一种，而 `规则: 随便一句` 这种空壳必须拦住。
        flat = body.split("\n")
        if not any("前提" in b for b in flat):
            return False, "shape_missing_前提行"
        if not any(("结论" in b or "分支" in b) for b in flat):
            return False, "shape_missing_结论行"
        return True, ""

    if modality == "table/matrix":
        lines = [b for b in body.split("\n")]
        has_sep = any(_TABLE_SEP.match(b.strip()) for b in lines)
        has_pipe = sum(1 for b in lines if b.strip().startswith("|")) >= 2
        if not (has_sep and has_pipe):
            return False, "shape_not_markdown_table"
        return True, ""

    if modality == "network/graph":
        if not first.startswith("关系图:"):
            return False, "shape_missing_关系图"
        if not any(_EDGE_START.match(b.strip()) for b in body.split("\n")):
            return False, "shape_missing_边"
        return True, ""

    return True, ""


def describe(modality: str) -> dict[str, Any]:
    """给 prompt 用的模态定义（模板正文放在 prompt 文件里，这里只给判据摘要）。"""
    return {"modality": modality, "shape": _SHAPE_HINT.get(modality, ""),
            "sample": _SHAPE_SAMPLE.get(modality, "")}


def repair_hint(modality: str) -> str:
    """被形状判据拒收后给模型的修复提示（含最小可抄示例）。"""
    item = describe(modality)
    if not item["shape"]:
        return ""
    sample = f"最小示例：\n{item['sample']}\n" if item["sample"] else ""
    return f"{modality} 的写法是：{item['shape']}\n{sample}"


# 结构化模态的**最小可抄示例**：拒收后直接回喂，比让他自己再猜一次省一轮。
_SHAPE_SAMPLE = {
    "rule/decision": ("规则: <一句话标题>\n  - 前提:\n      - <条件>\n"
                      "    结论: <动作>\n    例外: 无"),
    "table/matrix": ("表名: <表标题>\n| 列1 | 列2 |\n| --- | --- |\n| a | b |"),
    "network/graph": ("关系图: <一句话>\n- 起点: A\n  关系: 引用\n  终点: B"),
    "entity/attribute": "实体: <名称>\n- 属性: 值",
    "list/set": "集合: <上位概念>\n- 项1\n- 项2",
}


_SHAPE_HINT = {
    "concept/fact": "1~3 句自然语言，不用结构符号",
    "entity/attribute": "首行 `实体: <名称>`，其后每行 `- 属性: 值`",
    "list/set": "可选首行 `集合: <上位概念>`，其后每行 `- 项`",
    "hierarchy/tree": "首行 `关系: is_a|part_of`，缩进列表表达层级",
    "process/state": "首行 `flowchart TD` 或 `stateDiagram-v2`",
    "rule/decision": "首行 `规则:`，且要有 `前提` 与（`结论` 或 `分支`）行，`例外: 无` 补全",
    "table/matrix": "可选首行 `表名: <标题>`，其后 markdown 表（表头+分隔行+数据行）",
    "network/graph": "首行 `关系图:`，每条边三行 `- 起点:` / `关系:` / `终点:`",
}