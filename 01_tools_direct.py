"""Run the local Scrapeless LangChain tools directly, without an LLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scrapeless_tools import build_direct_tools

OUTPUT = Path(__file__).resolve().parent / "results" / "tools-output.json"
PREVIEW_CHARS = 220

DEFAULT_INPUTS: dict[str, dict[str, Any]] = {
    "search": {
        "q": "web scraping api",
        "hl": "en",
        "google_domain": "google.com",
    },
    "trends": {
        "q": "web scraping",
        "data_type": "related_topics",
        "hl": "en",
    },
    "unlocker": {
        "url": "https://example.com",
        "response_type": "markdown",
    },
    "scrape": {
        "urls": ["https://example.com"],
        "formats": ["markdown"],
    },
    "crawl": {
        "url": "https://books.toscrape.com/",
        "limit": 3,
        "formats": ["markdown"],
    },
}


def preview(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    single_line = " ".join(text.split())
    if len(single_line) <= PREVIEW_CHARS:
        return single_line
    return f"{single_line[: PREVIEW_CHARS - 1]}..."


def write_report(report: dict[str, Any]) -> str:
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    try:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(payload, encoding="utf-8")
    except OSError:
        return "report not written in this filesystem"
    return f"wrote results/{OUTPUT.name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Invoke the local Scrapeless LangChain tools directly.")
    parser.add_argument("--only", help=f"Comma-separated subset of: {', '.join(DEFAULT_INPUTS)}")
    args = parser.parse_args(argv)

    tools = build_direct_tools()
    selected = [name.strip() for name in args.only.split(",")] if args.only else list(DEFAULT_INPUTS)
    unknown = [name for name in selected if name not in DEFAULT_INPUTS]
    if unknown:
        raise SystemExit(f"Unknown tool(s): {', '.join(unknown)}. Choose from: {', '.join(DEFAULT_INPUTS)}")

    report: dict[str, Any] = {}
    failures = 0

    for name in selected:
        print(f"\n=== {name} ===")
        tool = tools[name]
        try:
            result = tool.invoke(DEFAULT_INPUTS[name])
        except Exception as error:
            failures += 1
            print(f"  failed  {type(error).__name__}: {str(error)[:220]}")
            report[name] = {
                "ok": False,
                "error": f"{type(error).__name__}: {str(error)[:400]}",
            }
            continue

        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        print(f"  ok      {len(text):,} chars")
        print(f"  preview {preview(result)}")
        report[name] = {
            "ok": True,
            "chars": len(text),
            "preview": preview(result),
        }

    outcome = write_report(report)
    working = sum(1 for entry in report.values() if entry["ok"])
    print(f"\n{working}/{len(selected)} tools returned data, {outcome}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
