import json
import logging
from datetime import datetime

from server.tools.cache import r

logger = logging.getLogger(__name__)

MAX_PER_DAY = 50
CALENDAR_PREFIX = "nanban:calendar"

_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y")
_TIME_FORMATS = ("%H:%M", "%H:%M:%S")


def normalize(date: str, time: str):
    """Return canonical (YYYY-MM-DD, HH:MM) or None if invalid."""
    d_str = str(date).strip()
    t_str = str(time).strip()

    parsed_date = None
    for fmt in _DATE_FORMATS:
        try:
            parsed_date = datetime.strptime(d_str, fmt)
            break
        except ValueError:
            continue

    if parsed_date is None:
        return None

    parsed_time = None
    for fmt in _TIME_FORMATS:
        try:
            parsed_time = datetime.strptime(t_str, fmt)
            break
        except ValueError:
            continue

    if parsed_time is None:
        return None

    return parsed_date.strftime("%Y-%m-%d"), parsed_time.strftime("%H:%M")


async def add_event(title: str, date: str, time: str) -> dict:
    title = str(title).strip()[:100]
    parsed = normalize(date, time)

    if not title or not parsed:
        return {
            "error": "title venum. date YYYY-MM-DD, time HH:MM (24h) format la kudunga."
        }

    norm_date, norm_time = parsed
    key = f"{CALENDAR_PREFIX}:{norm_date}"

    if await r.llen(key) >= MAX_PER_DAY:
        return {"error": "Oru naal ku max 50 events."}

    payload = json.dumps(
        {"title": title, "date": norm_date, "time": norm_time},
        ensure_ascii=False,
    )
    await r.rpush(key, payload)
    return {"saved": True, "date": norm_date, "title": title, "time": norm_time}


async def get_events(date: str) -> list | dict:
    parsed = normalize(date, "00:00")

    if not parsed:
        return {"error": "date YYYY-MM-DD format la kudunga."}

    norm_date = parsed[0]
    raw_items = await r.lrange(f"{CALENDAR_PREFIX}:{norm_date}", 0, -1)

    events = []
    for item in raw_items:
        try:
            event = json.loads(item)
        except (TypeError, json.JSONDecodeError):
            logger.warning("Skipping corrupted calendar entry for date %s", norm_date)
            continue

        if isinstance(event, dict):
            events.append({
                "title": str(event.get("title", "")),
                "date": str(event.get("date", norm_date)),
                "time": str(event.get("time", "")),
            })

    return sorted(events, key=lambda e: e.get("time", ""))