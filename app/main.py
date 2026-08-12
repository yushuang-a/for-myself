"""FastAPI 后端：静态页面 + /api/chat + /api/config。"""

import time

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.chat import chat
from app.chunking import split_into_chunks
from app.retrieve import build_index

STATIC_DIR = config.ROOT_DIR / "static"
KNOWLEDGE_DIR = config.ROOT_DIR / "knowledge"
MAX_SESSIONS = 100
RATE_WINDOW_SECONDS = 60

app = FastAPI(title="个人介绍聊天 Agent")

_index: dict | None = None
_sessions: dict[str, list[dict]] = {}
_rate: dict[str, list[float]] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


def load_knowledge() -> list[dict]:
    """读取 knowledge/*.md，切分成检索分块。"""
    chunks = []
    if KNOWLEDGE_DIR.exists():
        for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
            chunks.extend(split_into_chunks(md.read_text(encoding="utf-8"), md.stem))
    return chunks


def _get_index() -> dict:
    global _index
    if _index is None:
        _index = build_index(load_knowledge())
    return _index


def _check_rate(ip: str, max_per_minute: int, now: float | None = None) -> bool:
    """记录一次请求；超出限流返回 False。0 或负数表示不限流。"""
    if max_per_minute <= 0:
        return True
    now = time.time() if now is None else now
    stamps = _rate.setdefault(ip, [])
    stamps[:] = [t for t in stamps if now - t < RATE_WINDOW_SECONDS]
    if len(stamps) >= max_per_minute:
        return False
    stamps.append(now)
    return True


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def api_config() -> dict:
    cfg = config.load_config()
    return {
        "name": cfg.get("persona", {}).get("name", ""),
        "tagline": cfg.get("persona", {}).get("tagline", ""),
        "contact": cfg.get("contact", {}),
    }


@app.post("/api/chat", response_model=None)
def api_chat(req: ChatRequest, request: Request):
    ip = request.client.host if request.client else "unknown"
    if not _check_rate(ip, config.get_rate_limit()):
        return JSONResponse(
            {"reply": "消息发送太频繁了，请稍等一分钟再试。"}, status_code=429)
    history = _sessions.setdefault(req.session_id, [])
    cfg = config.load_config()
    reply = chat(req.message, history, _get_index(), cfg)
    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": reply})
    if len(history) > 20:
        del _sessions[req.session_id][:-20]
    # Evict oldest session when over capacity
    while len(_sessions) > MAX_SESSIONS:
        _sessions.pop(next(iter(_sessions)))
    return {"reply": reply}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
