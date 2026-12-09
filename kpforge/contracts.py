"""工具契约：导出为 md、加载校验、启动自检。

**一份契约，四个读者：**

    调用方     按 `params` 的 schema 调（参数严格校验）
    启动自检    核对契约与代码**不漂移**（注册表里有这个工具、schema 一致、
                impl 真能解析）
    编排/预算  按 `cost` / `max_tokens_per_call` 排预算、按 `deterministic`
                / `idempotent` 决定能否重试
    人          看清「这个工具要什么参数、返回什么、贵不贵、会写什么」

严格性：front matter 里出现未知键**直接报错**。理由与工具参数一致 ——
`token_limit` 写成 `tokne_limit` 这类笔误若被静默忽略，表现就是
「调了但参数没生效」，事后极难定位。

自检存在的理由：契约是纯文本、实现是代码，两者会各自演化。没有自检，
文档会慢慢变成谎言，而**一份说谎的契约比没有契约更危险**。
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

_FRONT_KEYS = {
    "id", "title", "kind", "impl", "params", "returns", "cost",
    "max_tokens_per_call", "side_effect", "deterministic", "idempotent",
    "parallel_safe", "timeout_s", "retries", "tags", "note",
}
KINDS = ("parse", "chunk", "score", "extract", "index", "gate", "replay", "meta")


class ContractError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _yaml_load(text: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:                                  # pragma: no cover
        raise ContractError("NO_YAML", "读取契约 front matter 需要 pyyaml")
    return yaml.safe_load(text) or {}


def _yaml_dump(data: dict[str, Any]) -> str:
    try:
        import yaml
    except ImportError:                                  # pragma: no cover
        raise ContractError("NO_YAML", "写出契约 front matter 需要 pyyaml")
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False).strip()


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """极简 front matter：首行 `---` 到下一个 `---`。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            head = "\n".join(lines[1:index])
            body = "\n".join(lines[index + 1:])
            return _yaml_load(head), body
    return {}, text


@dataclass
class Contract:
    id: str
    title: str
    kind: str
    impl: str
    params: dict[str, Any] = field(default_factory=dict)
    returns: str = ""
    cost: str = "free"
    max_tokens_per_call: int = 0
    side_effect: str = "pure"
    deterministic: bool = True
    idempotent: bool = True
    parallel_safe: bool = True
    timeout_s: float = 30.0
    retries: int = 0
    tags: list[str] = field(default_factory=list)
    note: str = ""
    source: Path | None = None

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "cost": self.cost,
                "params": sorted((self.params or {}).get("properties") or {}),
                "required": sorted((self.params or {}).get("required") or []),
                "tags": self.tags, "deterministic": self.deterministic,
                "idempotent": self.idempotent}


def load_contract(path: str | Path) -> Contract:
    source = Path(path)
    data, body = split_front_matter(source.read_text(encoding="utf-8"))
    if not data:
        raise ContractError("NO_FRONTMATTER",
                            f"{source.name} 缺少 front matter（首行必须是 ---）")
    unknown = sorted(set(data) - _FRONT_KEYS)
    if unknown:
        raise ContractError(
            "UNKNOWN_KEY",
            f"{source.name} 的 front matter 有未知键 {unknown}；"
            f"可用：{sorted(_FRONT_KEYS)}")
    cid = str(data.get("id") or source.stem).strip()
    impl = str(data.get("impl") or "").strip()
    if ":" not in impl:
        raise ContractError(
            "BAD_IMPL", f"{source.name} 的 impl 需要写成 `模块:函数`，收到 {impl!r}")
    kind = str(data.get("kind") or "meta")
    if kind not in KINDS:
        raise ContractError("BAD_KIND",
                            f"{source.name} 的 kind={kind!r} 不在 {KINDS}")
    params = data.get("params") or {}
    if not isinstance(params, dict) or params.get("type") != "object":
        raise ContractError("BAD_PARAMS",
                            f"{source.name} 的 params 必须是 object 型 JSON Schema")
    return Contract(
        id=cid, title=str(data.get("title") or cid), kind=kind, impl=impl,
        params=params, returns=str(data.get("returns") or ""),
        cost=str(data.get("cost") or "free"),
        max_tokens_per_call=int(data.get("max_tokens_per_call") or 0),
        side_effect=str(data.get("side_effect") or "pure"),
        deterministic=bool(data.get("deterministic", True)),
        idempotent=bool(data.get("idempotent", True)),
        parallel_safe=bool(data.get("parallel_safe", True)),
        timeout_s=float(data.get("timeout_s") or 30.0),
        retries=int(data.get("retries") or 0),
        tags=[str(t) for t in (data.get("tags") or [])],
        note=str(data.get("note") or ""), source=source)


# ------------------------------------------------------------------ export --
_KIND_BY_TAG = {"parse": "parse", "chunk": "chunk", "score": "score",
                "extract": "extract", "index": "index", "gate": "gate",
                "replay": "replay"}


def _kind_of(spec: Any) -> str:
    for tag in spec.tags:
        if tag in _KIND_BY_TAG:
            return _KIND_BY_TAG[tag]
    return "meta"


def _impl_of(spec: Any) -> str:
    """真实的声明位置，由注册时记录。空的话如实留空，不编一个。"""
    return str(getattr(spec, "impl", "") or "")


def export_contracts(registry: Any, out_dir: str | Path) -> list[Path]:
    """把注册表里的每个 Tool 导出成 `<id>.md` 契约。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for row in registry.manifest():
        spec = registry.get(row["name"]).spec
        front = {
            "id": spec.name,
            "title": (spec.description.split("。")[0][:40] or spec.name),
            "kind": _kind_of(spec),
            "impl": _impl_of(spec),
            "params": spec.params,
            "returns": spec.returns,
            "cost": spec.cost.value,
            "max_tokens_per_call": spec.max_tokens_per_call,
            "side_effect": spec.side_effect.value,
            "deterministic": spec.deterministic,
            "idempotent": spec.idempotent,
            "parallel_safe": spec.parallel_safe,
            "timeout_s": spec.timeout_s,
            "retries": spec.retries,
            "tags": list(spec.tags),
            "note": "",
        }
        body = f"{spec.description}\n\n"
        if spec.examples:
            body += "## 调用示例\n\n"
            for ex in spec.examples[:3]:
                body += f"- `{ex}`\n"
        text = f"---\n{_yaml_dump(front)}\n---\n\n{body}"
        path = out / f"{spec.name}.md"
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


# ------------------------------------------------------------------ selfcheck --
def self_check(registry: Any, contracts_dir: str | Path, *,
               strict: bool = True) -> dict[str, Any]:
    """启动自检：契约与代码是否漂移。

    检查项：
      1. 每个工具都有契约；每个契约都有对应工具（双向，防"文档写了没实现"）
      2. 契约里的 params schema 与注册表里的**逐字一致**
      3. 契约声明的 cost / 确定性 / 幂等 / 超时与注册表一致
      4. impl 指向的模块真能 import（防写了不存在的路径）
      5. 未知键、坏 kind、坏 params 直接报错（不静默忽略）
    """
    directory = Path(contracts_dir)
    problems: list[dict[str, Any]] = []
    if not directory.exists():
        return {"ok": False, "problems": [{"code": "NO_CONTRACTS_DIR",
                                           "message": f"{directory} 不存在"}],
                "checked": 0}

    loaded: dict[str, Contract] = {}
    for path in sorted(directory.glob("*.md")):
        try:
            contract = load_contract(path)
        except ContractError as exc:
            problems.append({"code": exc.code, "file": path.name,
                             "message": exc.message})
            continue
        if contract.id in loaded:
            problems.append({"code": "DUPLICATE_ID", "file": path.name,
                             "message": f"重复的契约 id：{contract.id}"})
            continue
        loaded[contract.id] = contract

    names = set(registry.names())

    for name in sorted(names - set(loaded)):
        problems.append({"code": "MISSING_CONTRACT", "tool": name,
                         "message": f"工具 {name} 没有契约文档"})
    for cid in sorted(set(loaded) - names):
        problems.append({"code": "ORPHAN_CONTRACT", "tool": cid,
                         "message": f"契约 {cid} 对应的工具不存在（文档写了没实现）"})

    for cid in sorted(names & set(loaded)):
        contract = loaded[cid]
        spec = registry.get(cid).spec
        if contract.params != spec.params:
            problems.append({
                "code": "PARAMS_DRIFT", "tool": cid,
                "message": "契约里的 params 与代码不一致",
                "diff": {"contract_only": sorted(
                    set((contract.params.get("properties") or {}))
                    - set((spec.params.get("properties") or {}))),
                    "code_only": sorted(
                        set((spec.params.get("properties") or {}))
                        - set((contract.params.get("properties") or {}))),
                    "required_contract": sorted(contract.params.get("required") or []),
                    "required_code": sorted(spec.params.get("required") or [])}})
        if contract.cost != spec.cost.value:
            problems.append({"code": "COST_DRIFT", "tool": cid,
                             "message": f"cost 契约={contract.cost} 代码={spec.cost.value}"})
        for attr in ("deterministic", "idempotent", "parallel_safe"):
            if getattr(contract, attr) != getattr(spec, attr):
                problems.append({"code": "FLAG_DRIFT", "tool": cid, "attr": attr,
                                 "message": f"{attr} 契约与代码不一致"})
        if float(contract.timeout_s) != float(spec.timeout_s):
            problems.append({"code": "TIMEOUT_DRIFT", "tool": cid,
                             "message": "timeout_s 契约与代码不一致"})
        module_name, _, attr = contract.impl.partition(":")
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:                       # noqa: BLE001
            problems.append({"code": "IMPL_NOT_IMPORTABLE", "tool": cid,
                             "message": f"{module_name} 无法 import: {exc}"})
        else:
            if attr and not hasattr(module, attr):
                problems.append({
                    "code": "IMPL_MISSING_ATTR", "tool": cid,
                    "message": f"契约声明 {contract.impl}，但 {module_name} 里没有 {attr}"})
            # 与代码自己记录的声明位置对照：不一致就是漂移
            code_impl = str(getattr(spec, "impl", "") or "")
            if code_impl and contract.impl != code_impl:
                problems.append({
                    "code": "IMPL_DRIFT", "tool": cid,
                    "message": f"impl 契约={contract.impl} 代码={code_impl}"})

    result = {"ok": not problems, "checked": len(loaded), "problems": problems,
              "drifted": sorted({p.get("tool") for p in problems if p.get("tool")})}
    if strict and problems:
        return result
    return result