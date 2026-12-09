"""切分服务（HTTP 门面 + 内核）。

`chunk_request` 是内核（可直接在进程内调用），`app` 是 FastAPI 门面。
"""

from .chunker import ServiceError, chunk_request

__all__ = ["ServiceError", "chunk_request"]