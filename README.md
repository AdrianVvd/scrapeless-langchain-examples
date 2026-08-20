# Scrapeless + LangChain Examples

This repo shows two ways to give a LangChain app live web access through Scrapeless without depending on the stale official `langchain-scrapeless` package:

- `01_tools_direct.py` runs five local LangChain `@tool` wrappers directly, with no LLM.
- `02_react_agent.py` builds a LangChain 1.x agent with the narrow search + fetch tool set and supports `OpenAI`, `OpenRouter`, and an offline `--dry-run`.

The tools are implemented locally in [`scrapeless_tools.py`](scrapeless_tools.py) and call the documented Scrapeless HTTP endpoints with `httpx`.

## Use cases

- **Research agents** — search for sources, fetch the selected pages, and answer from current page content.
- **RAG ingestion** — crawl documentation into Markdown before chunking and indexing it.
- **Competitive monitoring** — retrieve public product or pricing pages for downstream comparison.
- **Grounded answers** — require an agent to call a live search or fetch tool before it responds.

## Why this repo does not use `langchain-scrapeless`

As of **August 20, 2026**, the latest official integration is `langchain-scrapeless==0.1.3`, and its PyPI metadata still requires:

```text
langchain-core>=0.3.15,<0.4.0
```

That blocks a modern LangChain 1.x environment. It also keeps you on the old `langchain-core` line: PyPI JSON for `langchain-core 0.3.86` lists two security advisories, `PYSEC-2026-2193 / CVE-2026-34070` and `PYSEC-2026-2562 / CVE-2026-26013`, fixed only in `1.2.22` and `1.2.11` respectively.

So this repo takes the narrower, safer route:

- Keep the current LangChain 1.x line.
- Define local `@tool` wrappers.
- Call Scrapeless over its documented REST APIs instead of importing the incompatible integration.

## Pinned stack

`requirements.txt` pins the exact versions below. Each package reported an empty top-level `vulnerabilities` array in official PyPI JSON on **August 20, 2026**.

```text
langchain==1.3.15
langchain-core==1.6.0
langchain-openai==1.6.0
langgraph==1.2.11
openai==3.3.1
httpx==0.28.1
```

## Requirements

- Python 3.10+
- `SCRAPELESS_API_KEY` for live Scrapeless calls — [create or retrieve a Scrapeless API key](https://app.scrapeless.com/landing/guide)
- `OPENAI_API_KEY` or `OPENROUTER_API_KEY` for the live agent path

## Setup

```bash
git clone https://github.com/AdrianVvd/scrapeless-langchain-examples.git
cd scrapeless-langchain-examples
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Example 1: direct tools, no LLM

Run the tools directly first. This verifies the retrieval layer before you spend tokens on an agent loop.

```bash
export SCRAPELESS_API_KEY=your_key
python3 01_tools_direct.py
python3 01_tools_direct.py --only search,unlocker
```

The script runs these local tools:

- `scrapeless_deepserp_google_search`
- `scrapeless_deepserp_google_trends` — ⚠️ **currently failing upstream, see below**
- `scrapeless_universal_scraping`
- `scrapeless_crawler_scrape`
- `scrapeless_crawler_crawl`

### Known upstream failure: Google Trends

`scrapeless_deepserp_google_trends` **returns no data at present.** Result polling
answers `400` with `{"code": 200001, "message": "load failed."}` — an error raised
by the Scrapeless Trends actor itself, not by this wrapper. Last checked live on
**2026-08-20**, where it failed while the other four tools returned data in the
same run:

```
=== search    ===  ok      15,720 chars
=== trends    ===  failed  400 {'code': 200001, 'message': 'load failed.'}
=== unlocker  ===  ok         167 chars
=== scrape    ===  ok         455 chars
=== crawl     ===  ok      26,871 chars   (completed 3 / total 3)
```

`01_tools_direct.py` therefore **exits non-zero (1)** on a full run even though
4 of 5 tools succeed. That is expected until the actor is fixed. To exercise only
the working tools:

```bash
python3 01_tools_direct.py --only search,unlocker,scrape,crawl
```

The tool is left in place rather than deleted so it starts working again without a
code change once the actor recovers. Do not build a pipeline on it until then.

## Example 2: LangChain 1.x agent

The agent intentionally gets only two tools:

- `scrapeless_deepserp_google_search`
- `scrapeless_universal_scraping`

That keeps the model on a clearer search-then-read path than a five-tool bundle.

```bash
python3 02_react_agent.py --dry-run

export SCRAPELESS_API_KEY=your_key
export OPENROUTER_API_KEY=your_key
python3 02_react_agent.py "What does scrapeless.com claim it does?"

export OPENAI_API_KEY=your_key
python3 02_react_agent.py --model gpt-4o-mini "Summarize the top result"
```

`--dry-run` is credential-free for model providers and does not call Scrapeless or an LLM. It constructs and inspects the real LangChain 1.x agent graph, verifies that its model and tools nodes exist, and prints the tool surface the live agent would use.

## Expected output

The installed Python 3.12 dry-run was verified to print:

```text
dry-run complete: no model call made.
tools offered to the model (2):
  - scrapeless_deepserp_google_search
  - scrapeless_universal_scraping
graph nodes: __end__, __start__, model, tools

ready. Re-run with provider keys to answer:
  Search for 'scrapeless web scraping' and then fetch the top result. What does the page claim?
```

Live API and model output varies with the target page, provider, model, and time of execution. The checked-in [`results/tools-output.json`](results/tools-output.json) is a historical sample; rerun `01_tools_direct.py` with your own Scrapeless key to replace it with current results.

## Safety notes

- Target URLs are validated before any fetch, scrape, or crawl call.
- The local wrapper rejects localhost, private/link-local addresses, legacy numeric loopback forms, single-label intranet hosts, and common rebinding hostnames such as `*.nip.io` and `*.sslip.io`. It resolves DNS locally and rejects the target if lookup fails or if any returned A/AAAA address is not globally routable.
- This DNS check is a best-effort local preflight, not a complete SSRF boundary. Scrapeless resolves and fetches the target remotely after validation, so its DNS view can differ and an answer can change between the local check and the remote fetch (a DNS-rebinding/TOCTOU window). Deployments requiring a hard guarantee must enforce destination policy where the URL is actually dereferenced.
- Scrapeless API pagination URLs are accepted only when their normalized scheme, host, and effective port match the configured API origin. The local `httpx` client does not follow API redirects, and any 3xx response is rejected rather than replayed with the API token.
- Search and trends tools do not accept arbitrary fetch URLs, so the SSRF guardrails are concentrated on the tools that actually dereference targets.

## Verification status

This modernization pass is verified locally for:

- installing the exact pins in a fresh Python 3.12 virtual environment
- `pip check`, the complete unit suite, and the offline `--dry-run`
- `pip-audit 2.10.1 -r requirements.txt`, which reported no known vulnerabilities for these pins at verification time

The audit result is point-in-time evidence, not a claim that the dependency set is free of every vulnerability. This pass also does **not** claim a fresh live Scrapeless run. Real API execution still requires user-supplied credentials and was not re-verified here.

## Scrapeless resources

- [Scrapeless website](https://www.scrapeless.com/en/)
- [Universal Scraping API](https://www.scrapeless.com/en/product/universal-scraping-api)
- [API reference](https://apidocs.scrapeless.com/api-12948840)
- [JavaScript rendering guide](https://docs.scrapeless.com/en/universal-scraping-api/features/js-render/)
- [Scrapeless blog](https://www.scrapeless.com/en/blog)

## Project structure

```text
scrapeless-langchain-examples/
├── 01_tools_direct.py
├── 02_react_agent.py
├── scrapeless_tools.py
├── requirements.txt
├── results/tools-output.json
└── tests/
```

## License

MIT — see [LICENSE](LICENSE).
