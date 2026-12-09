"""RunContext — the only thing a Tool receives besides its kwargs.

Holds every ambient capability. Tools never import globals, so the same tool body
works under the v0 deterministic pipeline and under a future agent loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .budget import Budget
from .snapshot import SnapshotStore
from .types import stable_hash


@dataclass
class DiskCache:
    """Content-addressed cache. This is how parser idempotency is actually
    delivered: the VLM is not bit-reproducible, so "same input -> same output"
    is honoured by serving the same cached bytes."""

    root: Path
    namespace: str = "default"

    def _path(self, key: str) -> Path:
        d = self.root / self.namespace / key[:2]
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, default=str),
                       encoding="utf-8")
        tmp.replace(p)

    @staticmethod
    def key_for(*parts: Any) -> str:
        return stable_hash(list(parts))


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    llm: Any                       # LLMClient; typed loosely to avoid a cycle
    config: Any
    budget: Budget = field(default_factory=Budget)
    snapshot: SnapshotStore | None = None
    cache: DiskCache | None = None
    # mutable scratch shared across stages (e.g. parsed doc handle)
    state: dict[str, Any] = field(default_factory=dict)
    # 写边界。默认只允许写本次 run_dir —— fail-closed 的起点，不是"不限制"。
    policy: Any = None

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.snapshot is None:
            self.snapshot = SnapshotStore(self.run_dir, self.run_id)
        if self.cache is None:
            self.cache = DiskCache(self.run_dir / ".." / "cache", namespace="parse")
        if self.policy is None:
            from .fs_policy import WritePolicy

            self.policy = WritePolicy(roots=[str(self.run_dir),
                                             str(self.run_dir.resolve().parent / "cache")])
        self.snapshot.policy = self.policy