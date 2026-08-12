"""Example 2 — a LangGraph ReAct agent that can reach the live web.

The agent decides which Scrapeless tool to call. That is the whole point: you
give it a search tool and a fetch tool, and it works out that answering a
question about a page means fetching the page.

    export SCRAPELESS_API_KEY=your_key

    # either provider works — OpenRouter is picked up automatically if set
    export OPENAI_API_KEY=your_key
    export OPENROUTER_API_KEY=your_key

    python3 02_react_agent.py "What does scrapeless.com say it does?"
    python3 02_react_agent.py --model mistralai/mistral-nemo "..."   # pin a model
    python3 02_react_agent.py --dry-run                              # build graph, call no model

--dry-run needs no LLM key: it constructs the tools and the agent graph and
prints what the model would be offered. Use it to check your wiring before
spending tokens.
"""

from __future__ import annotations

import argparse
import os
import sys

from langchain_scrapeless import (
    ScrapelessDeepSerpGoogleSearchTool,
    ScrapelessUniversalScrapingTool,
)

# LangChain v1 moved the constructor: langgraph.prebuilt.create_react_agent is
# deprecated in favour of langchain.agents.create_agent. Both take (model, tools),
# so prefer the new one and fall back for older installs.
try:
    from langchain.agents import create_agent as build_agent
except ImportError:  # langchain < 1.0
    from langgraph.prebuilt import create_react_agent as build_agent

DEFAULT_QUESTION = "Search for 'scrapeless web scraping' and then fetch the top result. What does the page claim?"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Defaults chosen to be cheap. The agent only needs reliable tool calling, not
# reasoning depth — a small model is the right trade here.
DEFAULT_MODEL_OPENAI = "gpt-4o-mini"
DEFAULT_MODEL_OPENROUTER = "mistralai/mistral-nemo"


def build_tools() -> list:
    """Search to find pages, Universal Scraping to read them.

    Deliberately two tools, not five. A ReAct agent with a narrow, obviously
    distinct toolset picks correctly far more often than one holding five
    overlapping scrapers.
    """
    return [
        ScrapelessDeepSerpGoogleSearchTool(),
        ScrapelessUniversalScrapingTool(),
    ]


def resolve_provider(model_override: str | None) -> tuple[dict, str]:
    """Pick a provider from whichever key is present. Returns (ChatOpenAI kwargs, label).

    OpenRouter is OpenAI-API-compatible, so the same ChatOpenAI class drives both —
    only base_url and the model id differ.
    """
    openrouter = os.environ.get("OPENROUTER_API_KEY")
    if openrouter:
        return (
            {"model": model_override or DEFAULT_MODEL_OPENROUTER,
             "api_key": openrouter, "base_url": OPENROUTER_BASE_URL},
            "OpenRouter",
        )

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return ({"model": model_override or DEFAULT_MODEL_OPENAI}, "OpenAI")

    raise SystemExit(
        "No LLM key found. Set OPENAI_API_KEY or OPENROUTER_API_KEY, or run with "
        "--dry-run to verify the wiring without a model."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="ReAct agent with live web access via Scrapeless.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--model", help="Model id. Defaults to a cheap one for whichever provider is set.")
    parser.add_argument("--dry-run", action="store_true", help="Build the graph without calling the model")
    args = parser.parse_args()

    if not os.environ.get("SCRAPELESS_API_KEY"):
        raise SystemExit(
            "SCRAPELESS_API_KEY is not set. Get a key at "
            "https://app.scrapeless.com/passport/register and see .env.example"
        )

    tools = build_tools()

    if args.dry_run:
        # A placeholder key is enough: ChatOpenAI performs no network call at
        # construction or bind_tools time, so the real graph gets built and the
        # real bind_tools path is exercised. (FakeListChatModel cannot be used
        # here — it does not implement bind_tools, which the agent builder needs.)
        from langchain_openai import ChatOpenAI

        agent = build_agent(
            ChatOpenAI(model=args.model or DEFAULT_MODEL_OPENAI, api_key="dry-run-unused"), tools
        )
        print("graph built without calling a model.")
        print(f"tools offered to the model ({len(tools)}):")
        for tool in tools:
            print(f"  - {tool.name}: {(tool.description or '').splitlines()[0][:90]}")
        print(f"nodes in graph: {sorted(agent.get_graph().nodes)}")
        print(f"\nready. Set OPENAI_API_KEY and re-run without --dry-run to answer:\n  {args.question}")
        return 0

    model_kwargs, provider = resolve_provider(args.model)

    from langchain_openai import ChatOpenAI

    print(f"provider: {provider} · model: {model_kwargs['model']}\n")
    agent = build_agent(ChatOpenAI(**model_kwargs), tools)

    tool_calls = 0
    for chunk in agent.stream({"messages": [("human", args.question)]}, stream_mode="values"):
        message = chunk["messages"][-1]
        tool_calls += len(getattr(message, "tool_calls", None) or [])
        message.pretty_print()

    if tool_calls == 0:
        print("\nWarning: the model answered without calling a tool, so the answer is not "
              "grounded in live data. Name the tool explicitly in your prompt, or try a "
              "different model — small models vary a lot in tool-calling reliability.")
        return 1

    print(f"\n{tool_calls} tool call(s) made.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
