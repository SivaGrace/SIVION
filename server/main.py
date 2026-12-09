"""SIVION MCP server: personal assistant tools."""

import asyncio
import logging
import os

from mcp.server.fastmcp import FastMCP

from server.tools.cache import close_cache
from server.tools.calendar_tool import add_event, get_events
from server.tools.notes import add_note_impl, list_notes_impl
from server.tools.search import search_web
from server.tools.utils import calc, now
from server.tools.weather import fetch_weather

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "WARNING").upper(),
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)

mcp = FastMCP("SIVION")


@mcp.tool()
async def web_search(query: str, fresh: bool = False) -> dict:
    """Search the web and read relevant pages for factual information.

    Set fresh to true for news and recent events: dated news results are
    added. Leave it false for timeless facts.
    """
    if not query or not query.strip():
        return {"results": [], "pages": [], "error": "Search query is empty."}

    try:
        return await search_web(query.strip(), fresh)
    except Exception:
        logger.exception("Web search failed")
        return {
            "results": [],
            "pages": [],
            "error": "Web search is temporarily unavailable.",
        }


@mcp.tool()
async def get_weather(city: str) -> dict:
    """Get current weather for a city."""
    try:
        return await fetch_weather(city)
    except Exception:
        logger.exception("Weather request failed")
        return {"error": "Weather service is temporarily unavailable."}


@mcp.tool()
async def add_calendar_event(title: str, date: str, time: str) -> dict:
    """Add a calendar event. Date: YYYY-MM-DD, time: HH:MM (24-hour)."""
    try:
        return await add_event(title, date, time)
    except Exception:
        logger.exception("Calendar event creation failed")
        return {"error": "Could not create the calendar event."}


@mcp.tool()
async def get_calendar_events(date: str) -> dict:
    """Get calendar events for a date (YYYY-MM-DD)."""
    try:
        events = await get_events(date)
        if isinstance(events, dict) and "error" in events:
            return events
        return {"events": events}
    except Exception:
        logger.exception("Calendar retrieval failed")
        return {"error": "Could not retrieve calendar events."}


@mcp.tool()
async def add_note(title: str, content: str) -> dict:
    """Save a note with a title and content."""
    try:
        return await add_note_impl(title, content)
    except Exception:
        logger.exception("Note creation failed")
        return {"error": "Could not save the note."}


@mcp.tool()
async def list_notes() -> dict:
    """List all saved notes."""
    try:
        notes = await list_notes_impl()
        if isinstance(notes, dict) and "error" in notes:
            return notes
        return {"notes": notes}
    except Exception:
        logger.exception("Notes retrieval failed")
        return {"error": "Could not retrieve notes."}


@mcp.tool()
def calculate(expression: str) -> dict:
    """Calculate a mathematical expression."""
    try:
        return calc(expression)
    except Exception:
        logger.exception("Calculation failed")
        return {"error": "Could not calculate the expression."}


@mcp.tool()
def current_time(timezone: str = "Asia/Kolkata") -> dict:
    """Get the current date, day and time for an IANA timezone."""
    try:
        return now(timezone)
    except Exception:
        logger.exception("Current time request failed")
        return {"error": "Invalid timezone or time request."}


async def main():
    try:
        logger.info("Starting SIVION MCP server")
        await mcp.run_stdio_async()
    finally:
        await close_cache()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass