"""Measure Gemini latency directly (no fallback) to see why requests time out.

Run from the project folder:

    uv run python scripts/check_gemini.py
"""

import asyncio
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
ROUTER_LIKE = 'Return ONLY valid JSON: {"route": "chat", "query": ""}'


async def timed(label, make_call):
    start = time.perf_counter()

    try:
        result = await make_call()
        seconds = time.perf_counter() - start
        print(f"{label:28} OK    {seconds:5.1f}s  {result}")
    except Exception as exc:
        seconds = time.perf_counter() - start
        print(f"{label:28} FAIL  {seconds:5.1f}s  {type(exc).__name__}: {str(exc)[:160]}")


async def main():
    key = os.getenv("GEMINI_API_KEY", "").strip()

    if not key:
        raise SystemExit("GEMINI_API_KEY is missing in .env")

    # Long timeout: we want to see how slow it really is.
    client = AsyncOpenAI(base_url=BASE_URL, api_key=key, timeout=90, max_retries=0)

    print(f"Model: {MODEL}\n")

    async def plain(effort):
        extra = {"reasoning_effort": effort} if effort else None

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": ROUTER_LIKE}],
            extra_body=extra,
        )

        return repr((response.choices[0].message.content or "")[:40])

    async def streaming():
        start = time.perf_counter()
        first = None
        text = ""

        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say hello in one short sentence."}],
            stream=True,
            extra_body={"reasoning_effort": "low"},
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first is None:
                    first = time.perf_counter() - start
                text += chunk.choices[0].delta.content

        return f"first text after {first or 0:.1f}s, text={text[:40]!r}"

    await timed("no reasoning_effort", lambda: plain(None))
    await timed("reasoning_effort=low (1)", lambda: plain("low"))
    await timed("reasoning_effort=low (2)", lambda: plain("low"))
    await timed("reasoning_effort=low (3)", lambda: plain("low"))
    await timed("reasoning_effort=high", lambda: plain("high"))
    await timed("streaming, effort=low", streaming)

    await client.close()


if __name__ == "__main__":
    asyncio.run(main())