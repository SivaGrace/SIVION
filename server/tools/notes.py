import json
import logging
from datetime import datetime, timezone

from server.tools.cache import r

logger = logging.getLogger(__name__)

NOTES_KEY = "nanban:notes"
MAX_NOTES = 500

# list_notes output is truncated by the agent (MAX_TOOL_OUTPUT), so return
# only the newest notes with short previews instead of all 500 notes.
LIST_LIMIT = 10
PREVIEW_CHARS = 200


async def add_note_impl(title: str, content: str) -> dict:
    title = str(title).strip()[:100]
    content = str(content).strip()[:2000]

    if not title or not content:
        return {"error": "title and content rendum venum."}

    entry = json.dumps(
        {
            "title": title,
            "content": content,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        ensure_ascii=False,
    )
    await r.rpush(NOTES_KEY, entry)
    await r.ltrim(NOTES_KEY, -MAX_NOTES, -1)

    return {"saved": True, "title": title}


async def list_notes_impl(limit: int = LIST_LIMIT) -> list:
    """Return the newest notes first (limited, with content previews)."""
    safe_limit = max(1, min(int(limit), MAX_NOTES))
    raw = await r.lrange(NOTES_KEY, -safe_limit, -1)

    notes = []

    for item in raw:
        try:
            note = json.loads(item)
        except (TypeError, json.JSONDecodeError):
            logger.warning("Skipping corrupted note entry")
            continue

        if not isinstance(note, dict):
            continue

        content = str(note.get("content", ""))
        if len(content) > PREVIEW_CHARS:
            content = content[:PREVIEW_CHARS] + "..."

        notes.append({
            "title": str(note.get("title", "")),
            "content": content,
            "created_at": str(note.get("created_at", "")),
        })

    notes.reverse()  # newest first
    return notes