"""Append-only run snapshots.

Two jobs:
  1. 站点快照 — dump the exact input/output of each stage so a failure can be
     replayed and attributed to a stage instead of "the pipeline".
  2. events — one JSONL line per tool call (telemetry, Langfuse substrate).
     Deliberately NOT called trace.jsonl: `trace.jsonl` belongs to the harness
     trace contract (harness/trace.py), whose schema is validated and is the only
     input for attribution/replay. Two different things sharing one filename
     silently poisons attribution — which is exactly what happened once.
     export and for agent-loop debugging.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .types import stable_hash


class SnapshotStore:
    def __init__(self, run_dir: str | Path, run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.snap_dir = self.run_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self.policy: Any = None            # set by RunContext (write boundary)
        self._seq = 0

    # -- stage snapshots --------------------------------------------------- #

    def write(self, stage: str, payload: dict[str, Any]) -> Path:
        self._seq += 1
        name = f"{self._seq:03d}_{stage}.json"
        path = self.snap_dir / name
        body = {
            "run_id": self.run_id,
            "seq": self._seq,
            "stage": stage,
            "ts": time.time(),
            "payload": payload,
        }
        tmp = path.with_suffix(".json.tmp")
        # 落盘前过一遍写边界：这条路径是可注入的，不假设它是安全的
        if self.policy is not None:
            self.policy.check(path)
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        os.replace(tmp, path)
        return path

    def read(self, path: str | Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def latest(self, stage: str) -> dict[str, Any] | None:
        hits = sorted(self.snap_dir.glob(f"*_{stage}.json"))
        if not hits:
            return None
        return self.read(hits[-1])

    # -- events ------------------------------------------------------------- #

    def trace(self, event: dict[str, Any]) -> None:
        """Deprecated alias. Do not write trace.jsonl from here."""
        self.event(event)

    def event(self, event: dict[str, Any]) -> None:
        line = {"run_id": self.run_id, "ts": time.time(), **event}
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")

    def digest(self, obj: Any) -> str:
        """Stable content digest used for resume checks and cache keys."""
        return stable_hash(obj)