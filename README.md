# Nanban: AI assistant with MCP tools

A Tanglish-friendly personal assistant. An LLM (Groq or Ollama) routes each message to plain chat,
web search or MCP tools (weather, time, calculator, notes, calendar). It runs in the terminal or as
a streaming web chat.

## Setup

```bash
uv sync                      # install dependencies
cp .env.example .env         # Windows: copy .env.example .env
# edit .env and set GROQ_API_KEY
```

Redis is optional. Without it, notes, calendar and cache are kept in memory and lost on exit.

## Run

Terminal chat:

```bash
uv run python -m chatbot.cli
```

Web chat at http://127.0.0.1:8000:

```bash
uv run uvicorn web.app:app --port 8000
```

Notes:

- On Windows, do not use `--reload`. It switches uvicorn to an event loop that cannot start the MCP server subprocess.
- There is no login yet. Keep the server on 127.0.0.1 until authentication is added.

## Project layout

```
chatbot/   agent.py (routing + answers), stream_agent.py (streaming), llm.py, cli.py
server/    MCP server (main.py) and tools/ (search, weather, notes, calendar, cache, utils)
web/       app.py (FastAPI + SSE) and static/ (index.html, style.css, chat.js)
```

## API

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Chat page |
| `GET /health` | Health check (used by Docker and CI later) |
| `POST /api/chat` | `{session_id, message}`, streams Server-Sent Events |
| `GET /api/sources?session_id=...` | Web sources of the last answer |
| `POST /api/clear` | `{session_id}`, clears that conversation |