import asyncio
from types import SimpleNamespace

import pytest

from chatbot.agent import Agent
from chatbot.llm import retry_after
import server.tools.cache as cache_mod
from server.tools.calendar_tool import add_event, get_events, normalize
from server.tools.notes import add_note_impl, list_notes_impl
from server.tools.search import is_readable_site, is_safe_url, normalize_query
from server.tools.utils import calc, now


def test_calc():
    assert calc("(1250*18)/100")["result"] == 225
    assert calc("2^3")["result"] == 8
    assert "error" in calc("__import__('os')")


def test_now():
    assert now("Asia/Kolkata")["timezone"] == "Asia/Kolkata"
    assert "error" in now("Mars/Base")


def test_search_helpers():
    assert is_readable_site("https://en.wikipedia.org/wiki/Madurai")
    assert not is_readable_site("https://www.msn.com/en-in/news")
    assert normalize_query("tamilnadu ministers yaru sollunga") == "Tamil Nadu ministers"


def test_retry_after():
    assert retry_after(Exception("Please try again in 1m5s.")) == 65
    assert retry_after(Exception("try again in 7.66s")) == 7.66
    assert retry_after(Exception("try again in 340ms")) == pytest.approx(0.34)
    assert retry_after(Exception("no hint")) is None


def test_ssrf_blocks_private_and_non_http():
    assert not asyncio.run(is_safe_url("http://127.0.0.1/admin"))
    assert not asyncio.run(is_safe_url("http://169.254.169.254/latest/meta-data"))
    assert not asyncio.run(is_safe_url("file:///etc/passwd"))


def test_calendar_validation():
    assert normalize("2026-11-30", "10:00") == ("2026-11-30", "10:00")
    assert normalize("30-11-2026", "09:30") == ("2026-11-30", "09:30")
    assert normalize("2026-13-45", "10:00") is None
    assert normalize("2026-11-30", "25:00") is None


@pytest.mark.asyncio
async def test_cache_memory_fallback(monkeypatch):
    async def no_redis():
        return None

    monkeypatch.setattr(cache_mod, "get_redis", no_redis)
    cache_mod._memory_cache.clear()
    cache_mod._memory_lists.clear()
    cache_mod._memory_hashes.clear()

    await cache_mod.cache_set("unit_key", {"ok": True}, ttl=60)
    assert await cache_mod.cache_get("unit_key") == {"ok": True}

    await cache_mod.r.rpush("unit_list", "first", "second")
    assert await cache_mod.r.llen("unit_list") == 2
    assert await cache_mod.r.lrange("unit_list", 0, -1) == ["first", "second"]

    await cache_mod.r.hset("unit_hash", "k1", "v1")
    assert await cache_mod.r.hget("unit_hash", "k1") == "v1"
    assert await cache_mod.r.hgetall("unit_hash") == {"k1": "v1"}


@pytest.mark.asyncio
async def test_notes_and_calendar_persistence(monkeypatch):
    async def no_redis():
        return None

    monkeypatch.setattr(cache_mod, "get_redis", no_redis)
    cache_mod._memory_lists.clear()

    note_res = await add_note_impl("Deployment", "Use Docker and Redis")
    assert note_res["saved"] is True
    notes = await list_notes_impl()
    assert len(notes) >= 1
    assert notes[0]["title"] == "Deployment"

    ev_res = await add_event("Standup", "2026-12-05", "09:30")
    assert ev_res["saved"] is True
    events = await get_events("2026-12-05")
    assert len(events) == 1
    assert events[0]["title"] == "Standup"
    assert events[0]["time"] == "09:30"


class FakeLLM:
    def __init__(self):
        self.last_model = "fake-model"

    async def complete(self, messages, **kw):
        user_text = messages[-1]["content"]
        if "Classify the user's latest message" in user_text:
            return '{"route": "chat", "query": "", "fresh": false}'
        return "Vanakkam! Fake LLM response ready."


class DummySession:
    async def list_tools(self):
        return SimpleNamespace(tools=[])

    async def call_tool(self, name, arguments):
        return SimpleNamespace(content=[], isError=False)


@pytest.mark.asyncio
async def test_agent_with_fake_llm():
    agent = Agent(llm=FakeLLM(), session=DummySession(), name="Nanban")
    chunks = [part async for part in agent.reply("Vanakkam")]
    assert len(chunks) == 1
    assert "Vanakkam" in chunks[0]
    assert len(agent.history) == 2