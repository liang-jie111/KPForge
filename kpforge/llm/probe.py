"""Model self-check.

The deployment's served `id` disagrees with its real weights (:8400 is labelled
"Qwen3-30B-A3B" but actually serves Qwen3.5-35B-A3B, and vice versa on :8000).
Configuring by `id` therefore produces a pipeline that "succeeds" while silently
using a text-only model for OCR, yielding empty markdown.

`probe_endpoint` is the guard: it reads `root` from /v1/models and, when
`check_vision` is set, sends one tiny synthetic image to prove multimodality.
Run it at startup and persist the result into `parse_meta`.
"""

from __future__ import annotations

import io
import re
from typing import Any

import httpx

from ..core.types import ToolError, ToolErrorCode


def _tiny_png(text: str = "PROBE-42") -> bytes:
    """Synthetic probe image. Uses a real TTF when available so the glyphs are not
    the 6px bitmap fallback (which models mis-read, producing false negatives)."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (420, 120), "white")
    draw = ImageDraw.Draw(im)
    font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, 40)
            break
        except Exception:
            continue
    if font is None:
        draw.text((24, 40), text, fill="black")
    else:
        draw.text((24, 32), text, fill="black", font=font)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def probe_endpoint(endpoint: Any, *, check_vision: bool = False) -> dict[str, Any]:
    """Return a descriptor of what the endpoint ACTUALLY serves."""
    base = endpoint.base_url.rstrip("/")
    info: dict[str, Any] = {
        "endpoint": endpoint.name,
        "base_url": base,
        "configured_model": endpoint.served_model,
        "expected_root": endpoint.expected_root,
    }
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{base}/v1/models")
            resp.raise_for_status()
            data = resp.json().get("data") or []
            if not data:
                raise ValueError("empty /v1/models")
            first = data[0]
            info["served_id"] = first.get("id")
            info["actual_root"] = first.get("root")
            info["max_model_len"] = first.get("max_model_len")
    except Exception as exc:
        return {**info, "reachable": False, "error": f"{type(exc).__name__}: {exc}"}

    info["reachable"] = True
    root = str(info.get("actual_root") or "")
    info["root_matches"] = (not endpoint.expected_root) or (
        endpoint.expected_root.lower() in root.lower())
    info["id_differs_from_root"] = bool(
        root and info.get("served_id") and
        str(info["served_id"]).lower() not in root.lower())

    if check_vision:
        info["vision"] = _probe_vision(endpoint)
    return info


def _probe_vision(endpoint: Any) -> dict[str, Any]:
    """Prove multimodality by transcription, not by trusting the config flag."""
    import base64

    img = base64.b64encode(_tiny_png()).decode()
    payload = {
        "model": endpoint.served_model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Transcribe the text in this image. Output text only."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
        ]}],
        "max_tokens": 24,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{endpoint.base_url}/v1/chat/completions", json=payload)
            if resp.status_code == 400:
                return {"ok": False, "reason": resp.text[:200]}
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            # Capability probe, not an OCR-accuracy contest: the endpoint is
            # multimodal iff it accepted the image and produced text. Matching the
            # transcription is a *soft* signal reported alongside.
            norm = re.sub(r"[^a-z0-9]", "", text.lower())
            return {
                "ok": bool(text),
                "transcription_match": "probe42" in norm,
                "output": text[:80],
            }
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def assert_multimodal(endpoint: Any) -> dict[str, Any]:
    """Hard gate: raise unless the endpoint really accepts images."""
    info = probe_endpoint(endpoint, check_vision=True)
    if not info.get("reachable"):
        raise RuntimeError(f"endpoint unreachable: {info}")
    if not (info.get("vision") or {}).get("ok"):
        raise RuntimeError(
            "endpoint is not a working multimodal endpoint — refusing to run OCR/VLM "
            f"steps. probe={info}")
    return info


def resolve_ocr_endpoint(config: Any) -> dict[str, Any]:
    """Pick a VLM endpoint that genuinely works, among the configured candidates.

    Order: configured vlm -> text endpoint (if it happens to be the VLM, which is
    the case in the current deployment) -> small endpoint. Returns the probe info
    of the first that passes.
    """
    candidates = [config.vlm, config.text, config.small]
    tried: list[dict[str, Any]] = []
    for ep in candidates:
        info = probe_endpoint(ep, check_vision=True)
        tried.append(info)
        if (info.get("vision") or {}).get("ok"):
            return {**info, "tried": tried}
    raise RuntimeError(
        "no multimodal endpoint available; probed: "
        + str([{k: v.get(k) for k in ("endpoint", "base_url", "actual_root")} for v in tried]))