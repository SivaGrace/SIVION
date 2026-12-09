"""LLM client: Gemini / Groq / Ollama, fallback, rate-limit retry and streaming."""

import asyncio
import logging
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# gpt-oss models sometimes try to call a tool even though none was offered
# and the API fails with "Tool choice is none, but model called a tool".
# It is random, so such calls are retried this many times.
STREAM_ATTEMPTS = 3

# Matches durations such as "340ms", "12.5s", "7m12.5s", "1h2m3s".
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def retry_after(error: Exception) -> float | None:
    """Extract retry delay (seconds) from Retry-After header or error message."""

    try:
        headers = error.response.headers
        value = headers.get("retry-after")

        if value:
            try:
                return max(0.0, float(value))
            except ValueError:
                retry_time = parsedate_to_datetime(value)

                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)

                return max(
                    0.0,
                    (retry_time - datetime.now(timezone.utc)).total_seconds(),
                )
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass

    message = str(error)

    match = re.search(
        r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s)\s*)+)",
        message,
        re.IGNORECASE,
    )

    if match:
        parts = _DURATION_PART.findall(match.group(1).lower())

        if parts:
            return sum(
                float(number) * _DURATION_UNITS[unit]
                for number, unit in parts
            )

    return None


def describe(error: APIStatusError) -> str:
    """Return a user-friendly API error message."""

    if error.status_code == 429:
        wait = retry_after(error)

        if wait is not None:
            return (
                f"API rate limit reached. "
                f"Please try again after approximately {max(1, round(wait))} seconds."
            )

        return "API rate limit reached. Please try again later."

    if error.status_code == 413:
        return "The request contains too much data. Please shorten your question."

    if error.status_code == 401:
        return "API authentication failed. Please check your API key."

    if error.status_code == 403:
        return "API access denied. Please check your account or model permissions."

    if error.status_code >= 500:
        return "The AI provider is temporarily unavailable. Please try again."

    return f"AI provider returned an API error ({error.status_code})."


def _backend(kind, client, model):
    return SimpleNamespace(kind=kind, client=client, model=model)


class LLM:
    """Async LLM client supporting Gemini, Groq and Ollama.

    backends is an ordered list. The first one is used normally; when it is
    rate-limited or down, the next one takes over for a cooldown window.
    """

    def __init__(self):
        provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

        timeout = float(os.getenv("LLM_TIMEOUT", "45"))

        if timeout <= 0:
            raise ValueError("LLM_TIMEOUT must be greater than zero.")

        self.provider = provider
        self.backends = []
        self._clients = []

        def make_client(base_url, api_key, client_timeout=timeout):
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=client_timeout,
                max_retries=0,
            )
            self._clients.append(client)
            return client

        if provider == "ollama":
            client = make_client(
                os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                os.getenv("OLLAMA_API_KEY", "ollama"),
            )

            self.backends.append(
                _backend(
                    "ollama",
                    client,
                    os.getenv("OLLAMA_MODEL", "llama3.1").strip(),
                )
            )

        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")

            if not api_key:
                raise SystemExit("GROQ_API_KEY missing in .env file.")

            client = make_client(GROQ_BASE_URL, api_key)

            primary = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
            fallback = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()

            self.backends.append(_backend("groq", client, primary))

            if fallback and fallback != primary:
                self.backends.append(_backend("groq", client, fallback))

        elif provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                raise SystemExit("GEMINI_API_KEY missing in .env file.")

            client = make_client(
                GEMINI_BASE_URL,
                api_key,
                float(os.getenv("GEMINI_TIMEOUT", "30")),
            )

            self.backends.append(
                _backend(
                    "gemini",
                    client,
                    os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
                )
            )

            # Optional fallback for when the Gemini free limit is reached.
            groq_key = os.getenv("GROQ_API_KEY")

            if groq_key:
                self.backends.append(
                    _backend(
                        "groq",
                        make_client(GROQ_BASE_URL, groq_key),
                        os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
                    )
                )

        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER: {provider}. "
                "Use 'gemini', 'groq' or 'ollama'."
            )

        if not all(backend.model for backend in self.backends):
            raise ValueError("LLM model name cannot be empty.")

        # Index of the backend in use, and when we switched away from the
        # first one.
        self.i = 0
        self.since = 0.0

        self.max_attempts = 5
        self.max_wait = 45
        self.cooldown = 300               # default fallback hold window (seconds)
        self._active_cooldown = 0.0       # active cooldown for current switch
        self.last_model = ""              # model that answered the latest request

        self.reasoning_effort = os.getenv("REASONING_EFFORT", "low").strip().lower()

    def _switch_backend(self, reason, cooldown):
        """Move to the next backend. Returns False when there is none."""
        if self.i >= len(self.backends) - 1:
            return False

        current = self.backends[self.i]
        following = self.backends[self.i + 1]

        logger.warning(
            "%s %s; switching to %s",
            current.model,
            reason,
            following.model,
        )

        self.i += 1
        self.since = time.monotonic()
        self._active_cooldown = float(cooldown)

        return True

    def _options(self, backend, kw, effort):
        """Build request options for one backend."""
        options = dict(kw)
        raw_level = effort if effort is not None else self.reasoning_effort
        level = str(raw_level).strip().lower() if raw_level is not None else ""

        if backend.kind == "gemini":
            # Gemini 3.x manages sampling itself, so temperature is dropped.
            options.pop("temperature", None)

            if level == "minimal":
                level = "low"

            if level in ("low", "medium", "high"):
                extra_body = dict(options.get("extra_body") or {})
                extra_body["reasoning_effort"] = level
                options["extra_body"] = extra_body

            return options

        options.setdefault("temperature", 0.4)

        # GPT-OSS reasoning models support reasoning_effort.
        if backend.model.startswith("openai/gpt-oss") and level in ("low", "medium", "high"):
            extra_body = dict(options.get("extra_body") or {})
            extra_body["reasoning_effort"] = level
            options["extra_body"] = extra_body

        return options

    async def _call(self, messages, effort=None, **kw):
        """Call the selected backend with fallback and bounded retries."""

        # Return to the first backend once the cooldown has passed.
        if self.i > 0 and time.monotonic() - self.since >= self._active_cooldown:
            self.i = 0
            self._active_cooldown = 0.0

        server_retries = 0
        connection_retries = 0

        for attempt in range(self.max_attempts):
            backend = self.backends[self.i]
            options = self._options(backend, kw, effort)

            try:
                response = await backend.client.chat.completions.create(
                    model=backend.model,
                    messages=messages,
                    **options,
                )

                self.last_model = backend.model
                logger.info("LLM call answered by %s", backend.model)

                return response

            except APIStatusError as error:
                retryable = error.status_code == 429 or error.status_code >= 500

                if not retryable:
                    raise

                # Temporary server errors (for example 503 "overloaded")
                # often clear within a second or two: retry before switching.
                if error.status_code >= 500 and server_retries < 2:
                    server_retries += 1
                    await asyncio.sleep(1.5 * server_retries)
                    continue

                # Switch to the next backend when this one is rate-limited
                # or down.
                # After a rate limit, stay on the fallback until the limit
                # resets. After a server error, go back to the first backend
                # on the very next call (cooldown 0).
                if error.status_code == 429:
                    cooldown = min(max(retry_after(error) or 60, 15), self.cooldown)
                else:
                    cooldown = 0

                if self._switch_backend(
                    f"failed (HTTP {error.status_code})",
                    cooldown,
                ):
                    continue

                if error.status_code != 429:
                    raise

                # Last backend is rate-limited: wait if the delay is short.
                wait = retry_after(error)

                if (
                    wait is None
                    or wait > self.max_wait
                    or attempt == self.max_attempts - 1
                ):
                    raise

                await asyncio.sleep(wait + 0.5)

            except APIConnectionError as error:
                # Timeouts and network errors: try the next backend, or
                # retry once when there is none.
                if self._switch_backend(
                    f"unreachable ({type(error).__name__})",
                    0,
                ):
                    continue

                if connection_retries >= 1 or attempt == self.max_attempts - 1:
                    raise

                connection_retries += 1

        raise RuntimeError(
            "Unable to get a response after multiple attempts."
        )

    async def complete(self, messages, tools=None, **kw):
        """Get a complete response, optionally with tool definitions."""

        if tools is not None:
            kw["tools"] = tools

        # The "model called a tool" failure is random, so retry it. The
        # router and tool selector use this path and returned HTTP 400.
        for attempt in range(1, STREAM_ATTEMPTS + 1):
            try:
                return await self._call(messages, **kw)

            except APIError as error:
                tool_error = "tool" in str(error).lower()

                if tools is not None or not tool_error or attempt == STREAM_ATTEMPTS:
                    raise

                logger.warning(
                    "Model called a tool; retry %s/%s",
                    attempt,
                    STREAM_ATTEMPTS - 1,
                )

    async def stream(self, messages, **kw):
        """Stream response chunks as they are generated.

        If the model wrongly calls a tool before any text was sent, the
        request is retried (the failure is random). Once text has been
        streamed, errors are raised because a retry would repeat text.
        """

        for attempt in range(1, STREAM_ATTEMPTS + 1):
            started = False

            try:
                response = await self._call(
                    messages,
                    stream=True,
                    **kw,
                )

                async for chunk in response:
                    if not chunk.choices:
                        continue

                    content = chunk.choices[0].delta.content

                    if content:
                        started = True
                        yield content

                return

            except APIConnectionError as error:
                # Timed out or dropped before any text: use the next backend.
                if (
                    started
                    or attempt == STREAM_ATTEMPTS
                    or not self._switch_backend(
                        f"timed out while streaming ({type(error).__name__})",
                        0,
                    )
                ):
                    raise

            except APIError as error:
                tool_error = "tool" in str(error).lower()

                if started or not tool_error or attempt == STREAM_ATTEMPTS:
                    raise

                logger.warning(
                    "Model called a tool during streaming; retry %s/%s",
                    attempt,
                    STREAM_ATTEMPTS - 1,
                )

    async def close(self):
        """Close the underlying HTTP clients."""

        for client in self._clients:
            await client.close()