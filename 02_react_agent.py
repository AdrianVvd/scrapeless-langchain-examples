"""LangChain 1.x agent example with local Scrapeless-backed tools."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from scrapeless_tools import build_agent_tools

DEFAULT_QUESTION = (
    "Search for 'scrapeless web scraping' and then fetch the top result. "
    "What does the page claim?"
)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_OPENAI = "gpt-4o-mini"
DEFAULT_MODEL_OPENROUTER = "mistralai/mistral-nemo"
DRY_RUN_PLACEHOLDER_API_KEY = "unused-dry-run-placeholder-not-a-secret"
REQUIRED_AGENT_GRAPH_NODES = frozenset({"model", "tools"})

SYSTEM_PROMPT = """You answer questions using the provided live web tools.

Use the search tool to discover candidate pages.
Use the universal scraping tool to read a page before summarizing its claims.
Keep the final answer short and grounded in the fetched content.
"""


@dataclass(frozen=True)
class ProviderConfig:
    label: str
    model: str
    api_key: str
    base_url: str | None = None


def resolve_provider(model_override: str | None) -> ProviderConfig:
    """Prefer OpenRouter when both providers are configured."""

    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if openrouter_key:
        return ProviderConfig(
            label="OpenRouter",
            model=model_override or DEFAULT_MODEL_OPENROUTER,
            api_key=openrouter_key,
            base_url=OPENROUTER_BASE_URL,
        )

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return ProviderConfig(
            label="OpenAI",
            model=model_override or DEFAULT_MODEL_OPENAI,
            api_key=openai_key,
        )

    raise SystemExit(
        "No LLM key found. Set OPENAI_API_KEY or OPENROUTER_API_KEY, or run with --dry-run."
    )


def ensure_scrapeless_key() -> None:
    if os.environ.get("SCRAPELESS_API_KEY"):
        return
    raise SystemExit(
        "SCRAPELESS_API_KEY is not set. Export it before running the live agent path."
    )


def build_model(provider: ProviderConfig) -> ChatOpenAI:
    kwargs: dict[str, Any] = {
        "model": provider.model,
        "api_key": provider.api_key,
    }
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
    return ChatOpenAI(**kwargs)


def build_live_agent(provider: ProviderConfig) -> Any:
    return create_agent(
        model=build_model(provider),
        tools=build_agent_tools(),
        system_prompt=SYSTEM_PROMPT,
    )


def inspect_agent_graph(agent: Any) -> list[str]:
    nodes = sorted(str(name) for name in agent.get_graph().nodes)
    missing = REQUIRED_AGENT_GRAPH_NODES.difference(nodes)
    if missing:
        raise RuntimeError(
            f"LangChain agent graph is missing required nodes: {', '.join(sorted(missing))}."
        )
    return nodes


def render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def extract_tool_names(tool_calls: Any) -> list[str]:
    names: list[str] = []
    for tool_call in tool_calls or []:
        if isinstance(tool_call, dict):
            name = tool_call.get("name")
            if not name and isinstance(tool_call.get("function"), dict):
                name = tool_call["function"].get("name")
        else:
            name = getattr(tool_call, "name", None)
            if not name:
                function = getattr(tool_call, "function", None)
                name = getattr(function, "name", None) if function is not None else None
        if name:
            names.append(str(name))
    return names


def print_dry_run(question: str, model_override: str | None = None) -> int:
    tools = build_agent_tools()
    provider = ProviderConfig(
        label="Dry run",
        model=model_override or DEFAULT_MODEL_OPENAI,
        api_key=DRY_RUN_PLACEHOLDER_API_KEY,
    )
    agent = create_agent(
        model=build_model(provider),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
    nodes = inspect_agent_graph(agent)

    print("dry-run complete: no model call made.")
    print(f"tools offered to the model ({len(tools)}):")
    for tool in tools:
        print(f"  - {tool.name}")
    print(f"graph nodes: {', '.join(nodes)}")
    print(f"\nready. Re-run with provider keys to answer:\n  {question}")
    return 0


def run_agent(*, agent: Any, question: str) -> int:
    """Stream one question through the LangChain agent and report tool usage."""

    seen_messages = 0
    tool_calls_made = 0
    final_answer = ""

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        messages = list(chunk.get("messages") or [])
        new_messages = messages[seen_messages:]
        seen_messages = len(messages)

        for message in new_messages:
            tool_names = extract_tool_names(getattr(message, "tool_calls", None))
            if tool_names:
                tool_calls_made += len(tool_names)
                print(f"tool calls: {', '.join(tool_names)}")

            content = render_content(getattr(message, "content", None)).strip()
            if content:
                final_answer = content
                print(content)

    if final_answer:
        print(f"\nfinal answer:\n{final_answer}")

    if tool_calls_made == 0:
        print(
            "\nWarning: the model answered without calling a tool, so the answer is not grounded in live data."
        )
        return 1

    print(f"\n{tool_calls_made} tool call(s) made.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LangChain 1.x agent with live Scrapeless web tools."
    )
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--model", help="Override the default provider model.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and inspect the agent graph without calling a model or Scrapeless.",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        return print_dry_run(args.question, args.model)

    ensure_scrapeless_key()
    provider = resolve_provider(args.model)
    agent = build_live_agent(provider)

    print(f"provider: {provider.label} · model: {provider.model}\n")
    return run_agent(agent=agent, question=args.question)


if __name__ == "__main__":
    sys.exit(main())
