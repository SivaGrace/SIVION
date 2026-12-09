"""Command-line interface for Nanban AI assistant."""

import asyncio
import logging
import os
import re
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIStatusError

from chatbot.agent import Agent
from chatbot.llm import LLM, describe

# Keep the console clean: show only errors unless LOG_LEVEL is set.
# This runs before the MCP server is spawned, so the server inherits it too.
os.environ.setdefault("LOG_LEVEL", "ERROR")

logging.basicConfig(
    level=os.environ["LOG_LEVEL"].upper(),
    format="%(levelname)s: %(message)s",
)


async def main():
    llm = LLM()

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "server.main"],
        env=dict(os.environ),
    )

    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                print("Connecting to MCP server...")

                await session.initialize()

                agent = Agent(
                    llm,
                    session,
                    os.getenv("ASSISTANT_NAME", "Nanban"),
                )

                await agent.load_tools()

                print("Nanban AI Assistant Ready!")
                print("Commands: exit, /sources, /clear")

                while True:
                    try:
                        question = input("\nYou: ").strip()

                    except (EOFError, KeyboardInterrupt):
                        break

                    if not question:
                        continue

                    if question.lower() in ("exit", "quit"):
                        break

                    if question.lower() == "/clear":
                        agent.history.clear()
                        agent.sources.clear()
                        print("Bot: Pudhu chat start aachu.")
                        continue

                    if question.lower() == "/sources":
                        if agent.sources:
                            for source in agent.sources:
                                print(
                                    f"[{source['number']}] "
                                    f"{source['title']} | {source['url']}"
                                )
                        else:
                            print("Bot: Innum web sources illa.")
                        continue

                    print("Bot: ", end="", flush=True)

                    try:
                        async for chunk in agent.reply(question):
                            print(
                                re.sub(r"\*\*|`", "", str(chunk)),
                                end="",
                                flush=True,
                            )

                    except APIStatusError as error:
                        print(describe(error), end="")

                    except Exception as error:
                        print(
                            f"Edho thappu nadandhuduchu: {error}",
                            end="",
                        )

                    print()

    except Exception as error:
        print(f"\nMCP/Chatbot startup error: {error}")
        raise

    finally:
        close = getattr(llm, "close", None)

        if close:
            result = close()

            if asyncio.iscoroutine(result):
                await result

    print("\nBye!")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # Ctrl+C: exit quietly instead of printing a long traceback.
        print("\nBye!")