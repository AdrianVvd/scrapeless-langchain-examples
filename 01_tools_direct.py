"""Example 1 — invoke every Scrapeless LangChain tool directly, with no LLM.

LangChain tools are callables. You do not need a model, an agent, or an API key
for any LLM provider to run them — which makes this the right first step: prove
the data layer works before you spend tokens on the reasoning layer.

    export SCRAPELESS_API_KEY=your_key
    python3 01_tools_direct.py
    python3 01_tools_direct.py --only search,scrape
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from langchain_scrapeless import (
    ScrapelessCrawlerCrawlTool,
    ScrapelessCrawlerScrapeTool,
    ScrapelessDeepSerpGoogleSearchTool,
    ScrapelessDeepSerpGoogleTrendsTool,
    ScrapelessUniversalScrapingTool,
)

OUTPUT = Path(__file__).resolve().parent / "results" / "tools-output.json"
PREVIEW_CHARS = 220


def require_key() -> None:
    if not os.environ.get("SCRAPELESS_API_KEY"):
        raise SystemExit(
            "SCRAPELESS_API_KEY is not set. Get a key at "
            "https://app.scrapeless.com/passport/register and see .env.example"
        )


def require_data(result: Any, label: str) -> Any:
    """Reject empty payloads that arrive flagged as successful.

    The crawler tools can return {"success": true, "completed": 0, "total": 0,
    "data": []} — observed on a single-URL scrape that had succeeded moments
    earlier. Trusting `success` there gives you silent empty results, so the
    payload itself is what gets checked.
    """
    payload = result
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return result  # plain text (e.g. markdown) is fine as-is

    if isinstance(payload, dict) and "data" in payload and not payload.get("data"):
        raise ValueError(
            f"{label} returned success with an empty data array "
            f"(completed={payload.get('completed')}, total={payload.get('total')}) — retry"
        )
    return result


def retry_until_data(call: Callable[[], Any], label: str, attempts: int = 3, delay: int = 4) -> Any:
    """Call a crawler tool until it returns a non-empty payload.

    Both crawler tools intermittently return an empty success — the same
    single-URL scrape succeeded, then returned data: [] minutes later. Retrying
    is the practical fix; without it your pipeline records silent blanks.
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return require_data(call(), label)
        except ValueError as error:
            last_error = error
            if attempt < attempts - 1:
                print(f"  retry   {label}: empty payload, attempt {attempt + 2}/{attempts}")
                time.sleep(delay)
    raise last_error if last_error else RuntimeError(f"{label} failed")


def run_search() -> Any:
    """Google SERP through Deep SerpApi."""
    return ScrapelessDeepSerpGoogleSearchTool().invoke({
        "q": "web scraping api",
        "hl": "en",
        "google_domain": "google.com",
    })


def run_trends() -> Any:
    """Google Trends interest data."""
    return ScrapelessDeepSerpGoogleTrendsTool().invoke({
        "q": "web scraping",
        "data_type": "related_topics",
        "hl": "en",
    })


def run_unlocker() -> Any:
    """Fetch one page through the Universal Scraping API, as Markdown."""
    return ScrapelessUniversalScrapingTool().invoke({
        "url": "https://example.com",
        "response_type": "markdown",
    })


def run_scrape() -> Any:
    """Scrape one URL.

    One URL per call is deliberate. Passing a list of N>1 URLs returns only
    N-1 results — measured: 3 sent -> 2 returned, 2 sent -> 1 returned — and
    which URL is dropped varies between runs. Loop instead; see scrape_many().
    """
    return retry_until_data(
        lambda: ScrapelessCrawlerScrapeTool().invoke({
            "urls": ["https://example.com"],
            "formats": ["markdown"],
        }),
        "scrape",
    )


def scrape_many(urls: list[str]) -> list[Any]:
    """Workaround for the N-1 batch bug: one call per URL, nothing silently lost."""
    tool = ScrapelessCrawlerScrapeTool()
    return [tool.invoke({"urls": [url], "formats": ["markdown"]}) for url in urls]


def run_crawl() -> Any:
    """Follow links from a start URL. Keep `limit` small while testing."""
    return retry_until_data(
        lambda: ScrapelessCrawlerCrawlTool().invoke({
            "url": "https://books.toscrape.com/",
            "limit": 3,
        }),
        "crawl",
    )


TOOLS: dict[str, Callable[[], Any]] = {
    "search": run_search,
    "trends": run_trends,
    "unlocker": run_unlocker,
    "scrape": run_scrape,
    "crawl": run_crawl,
}

# Tools known to fail upstream. They still run — so you can tell when they are
# fixed — but their failure does not fail this script. See the README.
KNOWN_BROKEN = {
    "trends": "result polling returns HTTP 400 (failed 3/3 attempts on 2026-08-11)",
}


def preview(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    collapsed = " ".join(text.split())
    return collapsed[:PREVIEW_CHARS] + ("…" if len(collapsed) > PREVIEW_CHARS else "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Invoke Scrapeless LangChain tools directly.")
    parser.add_argument("--only", help=f"Comma-separated subset of: {', '.join(TOOLS)}")
    args = parser.parse_args()

    require_key()

    selected = [name.strip() for name in args.only.split(",")] if args.only else list(TOOLS)
    unknown = [name for name in selected if name not in TOOLS]
    if unknown:
        raise SystemExit(f"Unknown tool(s): {', '.join(unknown)}. Choose from: {', '.join(TOOLS)}")

    report: dict[str, Any] = {}
    failures = 0

    for name in selected:
        print(f"\n=== {name} ===")
        try:
            result = TOOLS[name]()
        except Exception as error:  # tool wrappers surface API errors as exceptions
            expected = KNOWN_BROKEN.get(name)
            label = "KNOWN BAD" if expected else "FAILED   "
            print(f"  {label} {type(error).__name__}: {str(error)[:180]}")
            if expected:
                print(f"            known issue: {expected}")
            else:
                failures += 1
            report[name] = {
                "ok": False,
                "known_broken": bool(expected),
                "error": f"{type(error).__name__}: {str(error)[:400]}",
            }
            continue

        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        print(f"  ok      {len(text):,} chars")
        print(f"  preview {preview(result)}")
        report[name] = {"ok": True, "chars": len(text), "preview": preview(result)}

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    working = sum(1 for entry in report.values() if entry["ok"])
    known_bad = sum(1 for entry in report.values() if entry.get("known_broken"))
    print(f"\n{working}/{len(selected)} tools returned data"
          + (f", {known_bad} known-broken skipped" if known_bad else "")
          + f" — wrote results/{OUTPUT.name}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
