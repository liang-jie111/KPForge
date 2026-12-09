"""KPForge 自己的模型端点读取（**不跨项目 import**）。

为什么单独有这个模块：
    启动脚本以前用 `PYTHONPATH=$KS_ROOT python3 -c "from src.config.settings import settings"`
    去 KS 里现取 Bedrock key —— 那是跨项目的隐藏耦合：KS 目录换路径/改类名/改端点结构，
    KPForge 的启动就断，而且靠 PYTHONPATH 注入才跑得起来。

    现在端点清单落在 KPForge 自己的 `config/llm_endpoints.json`，字段语义与 KS 的
    `LLMEndpoint` 对齐（但不 import 它）。优先级：
        环境变量（KPF_VIEW_MODEL_KEY 等） > 本文件 > `kpforge/config.py` 的代码默认值

用法：
    >>> from kpforge.llm_config import active_endpoint
    >>> ep = active_endpoint("bedrock")          # dict 或 {}
    >>> ep["api_key"], ep["base_url"]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# 默认路径：仓库根的 `config/llm_endpoints.json`（本文件在 `kpforge/` 下一层）
DEFAULT_ENDPOINTS_PATH = (Path(__file__).resolve().parent.parent
                          / "config" / "llm_endpoints.json")


def endpoints_path() -> Path:
    """端点清单路径；`KPF_LLM_ENDPOINTS` 可覆盖（测试/多实例用）。"""
    override = os.getenv("KPF_LLM_ENDPOINTS", "").strip()
    return Path(override) if override else DEFAULT_ENDPOINTS_PATH


def load_endpoints(path: str | Path | None = None) -> list[dict[str, Any]]:
    """读端点清单。文件缺失/坏掉时返回空列表 —— 启动脚本据此提示，而不是抛异常。"""
    target = Path(path) if path else endpoints_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return []
    items = raw.get("endpoints") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict) and item.get("base_url"):
            out.append(dict(item))
    return out


def active_endpoint(provider: str = "", name: str = "") -> dict[str, Any]:
    """挑一个可用的端点：`active` 不为 False，且 provider/name 命中。都没命中返回 `{}`。"""
    candidates = [e for e in load_endpoints() if e.get("active", True) is not False]
    for item in candidates:
        if provider and str(item.get("provider", "")).lower() != provider.lower():
            continue
        if name and str(item.get("name", "")) != name:
            continue
        return item
    return {}


def view_model_settings() -> dict[str, Any]:
    """doc_view 那套开关的**文件级默认值**（`kpforge/config.py` 用它兜底环境变量）。

    只返回非空项：调用方继续用 `os.getenv(...) or defaults.get(key, 代码默认值)`。
    """
    ep = active_endpoint("bedrock")
    mapping = {
        "url": ("base_url", str),
        "name": ("model", str),
        "key": ("api_key", str),
        "proxy": ("proxy", str),
        "timeout": ("timeout", float),
    }
    out: dict[str, Any] = {}
    for local_key, (remote_key, caster) in mapping.items():
        value = ep.get(remote_key)
        if value in (None, ""):
            continue
        try:
            out[local_key] = caster(value)
        except (TypeError, ValueError):
            continue
    return out