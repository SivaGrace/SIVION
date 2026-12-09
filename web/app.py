"""FastAPI web chat for SIVION: serves the UI and streams answers (SSE)."""

import asyncio
import json
import logging
import mimetypes
import os
import re
import sys
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIStatusError
from pydantic import BaseModel, Field

from chatbot.llm import LLM, describe
from chatbot.stream_agent import StreamingAgent
from server.tools.cache import allow_request, cache_get, cache_set, close_cache

# Set before the MCP server is spawned: it inherits the environment.
os.environ.setdefault("LOG_LEVEL", "WARNING")

logging.basicConfig(
    level=os.environ["LOG_LEVEL"].upper(),
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)

# On some Windows machines the registry maps .js to text/plain. With the
# nosniff header the browser then refuses to run chat.js, so set it explicitly.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

STATIC_DIR = Path(__file__).parent / "static"
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "SIVION")

SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_MESSAGE_CHARS = 2000
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "200"))
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", str(6 * 3600)))
RATE_LIMIT = int(os.getenv("CHAT_RATE_LIMIT", "20"))  # messages per minute per user/session
HISTORY_KEY_PREFIX = "chat:history:"
MAX_PERSISTED_MESSAGES = 40

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; "
        "base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

state = SimpleNamespace(llm=None, mcp=None, tools=[], sessions=OrderedDict())


class ChatSession:
    """One browser conversation: its own agent, history and lock."""

    def __init__(self, agent):
        self.agent = agent
        self.lock = asyncio.Lock()
        self.last_used = time.monotonic()


async def _load_persisted_history(agent: StreamingAgent, session_id: str) -> None:
    """Restore saved chat history from Redis/cache into agent if empty."""
    if getattr(agent, "history", None):
        return
    saved = await cache_get(f"{HISTORY_KEY_PREFIX}{session_id}")
    if isinstance(saved, list) and saved:
        agent.history = list(saved)[-MAX_PERSISTED_MESSAGES:]


async def _save_persisted_history(agent: StreamingAgent, session_id: str) -> None:
    """Persist current agent history to Redis/cache across server restarts."""
    history = getattr(agent, "history", None)
    if isinstance(history, list):
        await cache_set(
            f"{HISTORY_KEY_PREFIX}{session_id}",
            list(history)[-MAX_PERSISTED_MESSAGES:],
            ttl=SESSION_TTL,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm = LLM()

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "server.main"],
        env=dict(os.environ),
    )

    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                state.llm = llm
                state.mcp = session
                state.tools = (await session.list_tools()).tools

                logger.info("Loaded %s MCP tools", len(state.tools))

                yield
    finally:
        state.sessions.clear()
        await llm.close()
        await close_cache()


app = FastAPI(title="SIVION", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)

    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)

    return response


async def get_session(session_id: str) -> ChatSession:
    if not SESSION_ID.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session id.")

    sessions = state.sessions
    now = time.monotonic()

    # Drop idle sessions.
    for key in [
        key
        for key, item in sessions.items()
        if now - item.last_used > SESSION_TTL and not item.lock.locked()
    ]:
        del sessions[key]

    session = sessions.get(session_id)

    if session is None:
        agent = StreamingAgent(state.llm, state.mcp, ASSISTANT_NAME)
        agent.tools = state.tools  # tools are loaded once and shared
        await _load_persisted_history(agent, session_id)
        session = ChatSession(agent)
        sessions[session_id] = session

        # Evict the least recently used sessions above the cap.
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
    else:
        await _load_persisted_history(session.agent, session_id)

    session.last_used = now
    sessions.move_to_end(session_id)

    return session


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class SessionRequest(BaseModel):
    session_id: str


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "tools": len(state.tools)}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request):
    message = payload.message.strip()

    if not message:
        raise HTTPException(status_code=400, detail="Message is empty.")

    session = await get_session(payload.session_id)

    client_ip = request.client.host if request.client else "unknown"
    rate_key = f"chat:{payload.session_id}:{client_ip}"

    if not await allow_request(rate_key, limit=RATE_LIMIT, window=60):
        return JSONResponse(
            status_code=429,
            content={"detail": "Romba request anuppiteenga. Konjam neram kazhichu try pannunga."},
        )

    async def stream():
        # No await between this check and the lock, so it is race-free.
        if session.lock.locked():
            yield sse({
                "type": "error",
                "text": "Munnadi kelvikku answer innum varudhu. Konjam wait pannunga.",
            })
            return

        async with session.lock:
            try:
                async for event in session.agent.reply_stream(message):
                    yield sse(event)
                await _save_persisted_history(session.agent, payload.session_id)

            except APIStatusError as error:
                await _save_persisted_history(session.agent, payload.session_id)
                yield sse({"type": "error", "text": describe(error)})

            except asyncio.CancelledError:
                await _save_persisted_history(session.agent, payload.session_id)
                raise

            except Exception:
                await _save_persisted_history(session.agent, payload.session_id)
                logger.exception("Chat request failed")
                yield sse({
                    "type": "error",
                    "text": "Edho thappu nadandhuduchu. Marupadi try pannunga.",
                })

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/sources")
async def sources(session_id: str):
    session = await get_session(session_id)
    return {"sources": session.agent.sources}


@app.post("/api/clear")
async def clear(payload: SessionRequest):
    session = await get_session(payload.session_id)

    if session.lock.locked():
        raise HTTPException(
            status_code=409,
            detail="Response innum mudiyala. Mudinja apram clear pannunga.",
        )

    async with session.lock:
        session.agent.history.clear()
        session.agent.sources.clear()
        await cache_set(f"{HISTORY_KEY_PREFIX}{payload.session_id}", [], ttl=SESSION_TTL)

    return {"cleared": True}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")