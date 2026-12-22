"""Streaming variant of Agent for the web UI.

reply_stream() yields small event dicts that web/app.py sends to the
browser as Server-Sent Events:

    {"type": "status",  "text": "..."}        progress message
    {"type": "token",   "text": "..."}        piece of the answer
    {"type": "sources", "sources": [...]}     numbered web sources
    {"type": "done",    "model": "..."}
    {"type": "error",   "text": "..."}
"""

import asyncio
import logging

from openai import APIStatusError

from chatbot.agent import FOREIGN_CITATION, MAX_HISTORY, Agent
from chatbot.llm import describe

logger = logging.getLogger(__name__)

# Give up waiting for a closing marker after this many characters.
MAX_PENDING_CITATION = 80


class StreamingAgent(Agent):
    @staticmethod
    async def _strip_citations(chunks):
        """Remove 【...】 citations from a stream of text chunks.

        A marker can be split across chunks, so text from an opening 【
        is held back until the closing 】 arrives.
        """
        buffer = ""

        async for chunk in chunks:
            buffer = FOREIGN_CITATION.sub("", buffer + chunk)

            start = buffer.find("【")

            if start == -1 or len(buffer) - start > MAX_PENDING_CITATION:
                ready, buffer = buffer, ""
            else:
                ready, buffer = buffer[:start], buffer[start:]

            if ready:
                yield ready

        # An unterminated marker at the very end is dropped.
        leftover = buffer.split("【")[0]

        if leftover:
            yield leftover

    async def reply_stream(self, question):
        question = str(question).strip()

        if not question:
            yield {"type": "error", "text": "Please enter a question."}
            return

        self.sources = []
        if not isinstance(getattr(self, "history", None), list):
            self.history = []

        try:
            decision = await self.route(question)
            route = decision.get("route", "chat") if isinstance(decision, dict) else "chat"
            if route not in {"web", "tools", "chat"}:
                route = "chat"

            web_context = ""
            tool_context = ""

            if route == "web":
                yield {"type": "status", "text": "Searching the web..."}
                web_context = await self._web(
                    decision.get("query") or question,
                    bool(decision.get("fresh", False)),
                )

            elif route == "tools":
                yield {"type": "status", "text": "Using tools..."}
                tool_context = await self._tools(question)

                if tool_context is None:
                    tool_context = ""

            prompt = self._answer_prompt(question, web_context, tool_context)

            messages = [
                {"role": "system", "content": self.system()},
                {"role": "user", "content": prompt},
            ]

            parts = []

            async for piece in self._strip_citations(self.llm.stream(messages)):
                parts.append(piece)
                yield {"type": "token", "text": piece}

            answer = "".join(parts).strip()

            if not answer:
                answer = "Sorry, I couldn't generate a response."
                yield {"type": "token", "text": answer}

            if self.sources:
                yield {"type": "sources", "sources": self.sources}

            # Remember the exchange only after the full answer was delivered.
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            self.history = self.history[-MAX_HISTORY:]

            yield {"type": "done", "model": getattr(self.llm, "last_model", "")}

        except APIStatusError as error:
            yield {"type": "error", "text": describe(error)}

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception("Streaming reply failed")
            yield {
                "type": "error",
                "text": "Sorry, an unexpected error occurred. Please try again.",
            }