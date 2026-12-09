"""媒体资产（挖出来的图 + VLM 图注/转录）的唯一存放处。

## 为什么必须有唯一存放处

曾经同一张图在三处各存一份（实测 sha256 完全一致的 90518 字节 PNG）：

    _media/提前结清处理流程-一线版/media/fig0001.png       <- describe-images 挖的
    _frozen/提前结清处理流程-一线版/media/fig0001.png      <- freeze 又挖了一份
    _frozen/提前结清处理流程-一线版-v10/media/fig0001.png  <- 再 freeze 又一份

比字节重复更贵的是**重复付费**：每次 freeze 都重新调一次 VLM 转录（图注 + 转录两次
调用），而"同一张图、同一个提示词、同一个模型"早就已经问过了。

所以定死一条：**像素和 VLM 产物只住在 `_media/<doc_id>/`**，冻结基线只保存正文
（正文里已经有转录文本 `generated_spans`）并**引用**这里的路径 + sha256。

## 目录形状

    _media/<doc_id>/images.json     图清单：path/sha256/placeholder/description/transcription
    _media/<doc_id>/media/figNNNN.* 像素（挖图逻辑写在这里）

`images.json` 是**可复用缓存**：sha256 一致 + 有转录 ⇒ 不再调 VLM（成本归零）。
调模型的元信息（endpoint/模型名/提示词版本）一起存，模型或提示词变了自然失效。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MEDIA_ROOT = "_media"

# 提示词/转录口径变化时必须 +1：否则会拿旧口径的转录当新的用（静默错，最难查）。
TRANSCRIPTION_PROMPT_VERSION = "figure-transcribe-v1"


def doc_media_dir(source_path: str | Path, *, root: str | Path = MEDIA_ROOT) -> Path:
    """文档对应的媒体目录（按文件名主干；同一目录同名文档视为同一份资产）。"""
    return Path(root) / Path(source_path).stem


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sidecar_path(media_dir: str | Path) -> Path:
    return Path(media_dir) / "images.json"


def load_sidecar(media_dir: str | Path) -> dict[str, Any] | None:
    p = sidecar_path(media_dir)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def save_sidecar(media_dir: str | Path, payload: dict[str, Any]) -> Path:
    p = sidecar_path(media_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def reusable_transcriptions(
    media_dir: str | Path, images: list[dict[str, Any]], *,
    prompt_version: str = TRANSCRIPTION_PROMPT_VERSION,
) -> dict[str, str]:
    """从 `_media` 里取**可复用**的转录：`ref -> 转录文本`。

    复用条件（缺一不可，宁可不复用也不要错用）：
      1. sha256 一致（同一张像素，不是"同名文件"）；
      2. 有非空 `transcription`；
      3. `transcription_prompt_version` 与当前口径一致（缺这个字段=老数据，不复用）。
    """
    payload = load_sidecar(media_dir)
    if not payload:
        return {}
    cached: dict[str, str] = {}
    for item in payload.get("images") or []:
        ref = str(item.get("ref") or "")
        if not ref:
            continue
        cached[ref] = {
            "sha256": item.get("sha256"),
            "text": item.get("transcription"),
            "version": item.get("transcription_prompt_version"),
        }  # type: ignore[assignment]
    out: dict[str, str] = {}
    for im in images:
        ref = str(im.get("ref") or "")
        hit = cached.get(ref) or {}
        if not ref or not hit:
            continue
        if hit.get("sha256") != im.get("sha256"):
            continue
        if hit.get("version") != prompt_version:
            continue
        text = str(hit.get("text") or "").strip()
        if text:
            out[ref] = text
    return out


def merge_into_sidecar(media_dir: str | Path, doc: Any, *,
                       source_path: str, model_id: str | None,
                       prompt_version: str = TRANSCRIPTION_PROMPT_VERSION,
                       ) -> Path:
    """把本次解析的图条目写进 `_media/<doc_id>/images.json`（全量覆盖，同源同目录）。"""
    payload = {
        "doc_id": getattr(doc, "doc_id", None),
        "source_path": str(source_path),
        "parser_model_id": model_id,
        "vision_ok": True,
        "summary": {"image_count": len(doc.sidecar.get("images") or [])},
        "transcription_prompt_version": prompt_version,
        "note": "唯一媒体存放处：冻结基线只引用这里的 path/sha256，不再各存一份",
        "images": doc.sidecar.get("images") or [],
    }
    for item in payload["images"]:
        item.setdefault("transcription_prompt_version", prompt_version)
    return save_sidecar(media_dir, payload)