"""写读边界。

**它解决的不是恶意代码，而是「合法但错误的写入」。**

模型要把一份产物写进 `runs/`，却因为路径算错、或者把 `../` 拼多了一格，落到了源码文件上。
进程身份是合法的，容器拦不住这种写入 —— 只有白名单 + 覆盖哈希能拦。

三条规则，全部 fail-closed：

1. **白名单根**：目标 realpath 必须落在声明的写根之内；**空列表 = 一个都不许写**
   （不是「不限制」）。
2. **拒绝对称链接**：从根到目标的每一级都不许是符号链接 —— 否则「先在根里建个链接
   指向 /etc，再往链接里写」就绕过了第 1 条。
3. **覆盖要带哈希**：覆盖模式必须给 `expected_sha256`，对不上就拒绝 —— 让
   「覆盖别人刚写的东西」这件事在调用方显式化。

对解析层尤其要紧：`content.md` 是不可变基准，理应只能覆盖一次、且必须证明
自己覆盖的就是上一次那份。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class WriteDenied(Exception):
    def __init__(self, code: str, message: str, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class WritePolicy:
    """白名单写边界。`roots` 为空 = 什么都不许写（fail-closed）。"""

    roots: list[str] = field(default_factory=list)
    allow_overwrite: bool = False

    def __post_init__(self) -> None:
        self._real_roots = [Path(r).expanduser().resolve() for r in self.roots]

    # -- introspection ------------------------------------------------------ #

    @property
    def is_open(self) -> bool:
        return bool(self._real_roots)

    def describe(self) -> dict[str, Any]:
        return {"roots": [str(r) for r in self._real_roots],
                "allow_overwrite": self.allow_overwrite,
                "is_open": self.is_open}

    # -- checks ------------------------------------------------------------- #

    def check(self, target: str | Path, *,
              expected_sha256: str | None = None) -> Path:
        """校验一次写入是否被允许，返回已解析的目标路径。

        判定顺序是刻意的：**先查符号链接，再查白名单**。一个指向根外的链接
        既违反第 1 条也违反第 2 条，但"链接被拒"是更准确的原因，
        报越界会把这类攻击伪装成"路径算错了"。
        """
        if not self._real_roots:
            raise WriteDenied("NO_ROOT",
                              "写边界未声明任何写根：按 fail-closed 一律拒绝写入",
                              {"target": str(target)})

        raw = Path(target).expanduser()
        parent = raw.parent
        parent.mkdir(parents=True, exist_ok=True)

        # 1) 按**未解析**路径找写根，再逐级查符号链接
        raw_roots = [Path(r) for r in self.roots]
        raw_root = next((r for r in raw_roots if _is_within_raw(raw, r)), None)
        if raw_root is not None:
            _reject_symlink_chain(raw, raw_root)

        # 2) 白名单根（按 realpath 判，防 ../ 与链接绕过）
        resolved = parent.resolve() / raw.name
        if not any(_is_within(resolved, root) for root in self._real_roots):
            raise WriteDenied(
                "OUTSIDE_ROOT",
                f"{resolved} 不在允许的写根内",
                {"target": str(resolved),
                 "roots": [str(r) for r in self._real_roots]})

        # 目标文件自身也不许是链接
        if resolved.is_symlink():
            raise WriteDenied("SYMLINK_REFUSED",
                              f"{resolved} 本身是符号链接",
                              {"target": str(resolved)})

        # 3) 覆盖必须带哈希
        if resolved.exists() and resolved.is_file():
            if not self.allow_overwrite:
                raise WriteDenied(
                    "OVERWRITE_FORBIDDEN",
                    f"{resolved} 已存在，且该策略不允许覆盖",
                    {"target": str(resolved)})
            if expected_sha256 is None:
                raise WriteDenied(
                    "OVERWRITE_NEEDS_HASH",
                    f"{resolved} 已存在：覆盖必须给出 expected_sha256",
                    {"target": str(resolved), "actual": sha256_of(resolved)})
            actual = sha256_of(resolved)
            if actual != expected_sha256:
                raise WriteDenied(
                    "HASH_MISMATCH",
                    f"{resolved} 的现有内容与期望哈希不一致",
                    {"target": str(resolved), "expected": expected_sha256,
                     "actual": actual})
        return resolved

    def write(self, target: str | Path, text: str, *,
              expected_sha256: str | None = None) -> dict[str, Any]:
        resolved = self.check(target, expected_sha256=expected_sha256)
        data = text.encode("utf-8")
        tmp = resolved.with_suffix(resolved.suffix + ".tmp")
        tmp.write_bytes(data)              # 先写临时文件，再原子替换
        os.replace(tmp, resolved)
        return {"path": str(resolved), "sha256": sha256_bytes(data),
                "bytes": len(data), "overwrote": bool(expected_sha256)}


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_within_raw(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _reject_symlink_chain(path: Path, root: Path) -> None:
    """从写根一路查到目标，**每一级都不许是符号链接**。

    为什么逐级查而不是只查目标：先在根里建一个链接指向 /etc，
    再往"链接里的文件"写，白名单的 realpath 检查就成了摆设。
    """
    chain: list[Path] = [root]
    try:
        rel = path.relative_to(root)
    except ValueError:
        raise WriteDenied("OUTSIDE_ROOT", f"{path} 不在写根 {root} 内")
    for part in rel.parts:
        chain.append(chain[-1] / part)
        if chain[-1].is_symlink():
            raise WriteDenied(
                "SYMLINK_REFUSED",
                f"写路径上的 {chain[-1]} 是符号链接（可能绕过白名单根）",
                {"component": str(chain[-1]), "target": str(path)})