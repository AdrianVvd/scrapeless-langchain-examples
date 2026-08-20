"""Local LangChain tools backed by the documented Scrapeless HTTP APIs."""

from __future__ import annotations

import ipaddress
import os
import socket
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

import httpx
from langchain.tools import tool

SCRAPELESS_API_URL = "https://api.scrapeless.com"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_MAX_POLLS = 60
UNIVERSAL_RESPONSE_TYPES = frozenset(
    {"html", "plaintext", "markdown", "png", "jpeg", "network", "content"}
)
UNIVERSAL_CONTENT_OUTPUTS = frozenset(
    {
        "phone_numbers",
        "headings",
        "images",
        "audios",
        "videos",
        "links",
        "menus",
        "hashtags",
        "emails",
        "metadata",
        "tables",
        "favicon",
    }
)
UNIVERSAL_SELECTOR_RESPONSE_TYPES = frozenset(
    {"html", "plaintext", "markdown", "png", "jpeg"}
)
SCRAPE_IN_PROGRESS_STATUSES = frozenset({"scraping"})
CRAWL_IN_PROGRESS_STATUSES = frozenset(
    {"active", "paused", "pending", "queued", "waiting", "scraping"}
)

_BLOCKED_HOSTS = {
    "localhost",
    "localdomain",
    "intranet",
    "internal",
    "home",
}
_BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".intranet",
    ".home",
    ".localdomain",
    ".localtest.me",
    ".nip.io",
    ".sslip.io",
)


def _compact_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


def _named_tool(name: str) -> Callable[[Callable[..., Any]], Any]:
    def decorator(func: Callable[..., Any]) -> Any:
        try:
            wrapped = tool(name)(func)
        except TypeError:
            wrapped = tool(name=name)(func)
        if getattr(wrapped, "name", None) != name:
            try:
                wrapped.name = name
            except Exception:
                pass
        return wrapped

    return decorator


def _coerce_public_hostname(hostname: str) -> str:
    normalized = hostname.strip().rstrip(".").lower()
    if not normalized:
        raise ValueError("Target URL must include a hostname.")
    try:
        ascii_host = normalized.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError(f"Target URL hostname is invalid: {hostname!r}") from exc
    return ascii_host


def _require_public_address(hostname: str, raw_address: str) -> None:
    try:
        address = ipaddress.ip_address(raw_address)
    except ValueError as exc:
        raise ValueError(
            f"Target host resolved to an invalid IP address: {hostname}"
        ) from exc

    if (
        not address.is_global
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise ValueError(f"Target host resolves to a non-public IP address: {hostname}")


def validate_target_url(url: str) -> str:
    """Reject locally resolved non-public targets before they reach the scraper."""

    candidate = url.strip()
    parsed = urlparse(candidate)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// targets are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("Target URLs with embedded credentials are not allowed.")
    if not parsed.hostname:
        raise ValueError("Target URL must include a hostname.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Target URL contains an invalid port.") from exc
    if port == 0:
        raise ValueError("Target URL contains an invalid port.")

    hostname = _coerce_public_hostname(parsed.hostname)
    if hostname in _BLOCKED_HOSTS or hostname.endswith(_BLOCKED_SUFFIXES):
        raise ValueError(f"Target host is not allowed: {hostname}")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None

    if address is not None:
        _require_public_address(hostname, str(address))
        return candidate

    if "." not in hostname:
        raise ValueError(f"Target host must be public, not single-label: {hostname}")

    try:
        answers = socket.getaddrinfo(
            hostname,
            None,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
    except (socket.gaierror, OSError) as exc:
        raise ValueError(
            f"Target host could not be resolved safely: {hostname}"
        ) from exc

    resolved_addresses: list[str] = []
    for family, _socket_type, _protocol, _canonical_name, socket_address in answers:
        if family not in {socket.AF_INET, socket.AF_INET6}:
            continue
        resolved_address = socket_address[0]
        _require_public_address(hostname, resolved_address)
        resolved_addresses.append(resolved_address)

    if not resolved_addresses:
        raise ValueError(
            f"Target host did not resolve to an IPv4 or IPv6 address: {hostname}"
        )

    return candidate


def _validate_universal_response_options(
    *,
    response_type: str,
    outputs: list[str] | None,
    selector: str | None,
) -> None:
    if outputs is not None:
        if not isinstance(outputs, list) or not all(
            isinstance(output, str) for output in outputs
        ):
            raise ValueError("outputs must be a list of strings.")
        if response_type != "content":
            raise ValueError("outputs is only supported when response_type='content'.")
        unsupported_outputs = sorted(set(outputs).difference(UNIVERSAL_CONTENT_OUTPUTS))
        if unsupported_outputs:
            raise ValueError(
                f"Unsupported content output: {', '.join(unsupported_outputs)}."
            )

    if selector is not None and response_type not in UNIVERSAL_SELECTOR_RESPONSE_TYPES:
        raise ValueError(
            f"selector is not supported when response_type={response_type!r}."
        )


def _crawler_job_status(
    payload: Any,
    *,
    in_progress_statuses: frozenset[str],
) -> str:
    if not isinstance(payload, dict):
        raise RuntimeError("Scrapeless crawler returned a non-object status payload.")
    if payload.get("success") is False:
        raise RuntimeError("Scrapeless crawler reported success=false.")
    if payload.get("error"):
        raise RuntimeError(f"Scrapeless crawler reported an error: {payload['error']}")

    status = payload.get("status")
    if status == "completed" or status in in_progress_statuses:
        return status
    raise RuntimeError(f"Scrapeless crawler returned unsupported status {status!r}.")


def _normalized_http_origin(parsed_url: Any) -> tuple[str, str, int]:
    scheme = parsed_url.scheme.lower()
    hostname = parsed_url.hostname
    if scheme not in {"http", "https"} or not hostname:
        raise ValueError("URL must include an http:// or https:// origin.")
    if parsed_url.username or parsed_url.password:
        raise ValueError("URL origins with embedded credentials are not allowed.")

    normalized_hostname = _coerce_public_hostname(hostname)
    try:
        explicit_port = parsed_url.port
    except ValueError as exc:
        raise ValueError("URL origin contains an invalid port.") from exc
    effective_port = (
        explicit_port
        if explicit_port is not None
        else (443 if scheme == "https" else 80)
    )
    return scheme, normalized_hostname, effective_port


class ScrapelessClient:
    """Small HTTP client for the documented Scrapeless REST endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str = SCRAPELESS_API_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_polls: int = DEFAULT_MAX_POLLS,
        http_client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.max_polls = max_polls
        self._http_client = http_client

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError(
                "SCRAPELESS_API_KEY is not set. Export it before invoking a live Scrapeless tool."
            )
        return {
            "x-api-token": self.api_key,
            "content-type": "application/json",
            "accept": "application/json",
        }

    def _client(self) -> Any:
        if self._http_client is None:
            self._http_client = httpx.Client(
                timeout=self.timeout_seconds,
                follow_redirects=False,
            )
        return self._http_client

    def _build_url(self, path_or_url: str) -> str:
        joined_url = urljoin(f"{self.base_url}/", path_or_url)
        try:
            base_origin = _normalized_http_origin(urlparse(self.base_url))
            joined_origin = _normalized_http_origin(urlparse(joined_url))
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid Scrapeless API pagination URL: {path_or_url}"
            ) from exc
        if joined_origin != base_origin:
            raise RuntimeError(
                f"Unexpected Scrapeless API origin in pagination URL: {path_or_url}"
            )
        return joined_url

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        url = self._build_url(path_or_url)
        try:
            response = self._client().request(
                method,
                url,
                headers=self._headers(),
                json=json_body,
                follow_redirects=False,
            )
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"Scrapeless API request timed out: {method} {url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Scrapeless API request failed: {method} {url}: {exc}"
            ) from exc

        status_code = getattr(response, "status_code", None)
        if status_code is None:
            raise RuntimeError(
                "Scrapeless API response did not include an HTTP status code."
            )
        if 300 <= status_code < 400:
            raise RuntimeError(
                f"Scrapeless API {method} {url} returned redirect status {status_code}; "
                "redirects are not allowed."
            )

        try:
            payload = response.json()
        except Exception as exc:
            body = getattr(response, "text", "")
            raise RuntimeError(
                f"Scrapeless API returned non-JSON payload for {method} {url}: {body[:200]}"
            ) from exc

        if status_code >= 400:
            raise RuntimeError(
                f"Scrapeless API {method} {url} failed with status {status_code}: {payload}"
            )

        return status_code, payload

    @staticmethod
    def _unwrap(payload: Any) -> Any:
        if isinstance(payload, dict) and "data" in payload:
            return payload["data"]
        return payload

    def _poll_until_ready(self, result_path_or_url: str) -> Any:
        for attempt in range(self.max_polls):
            status_code, payload = self._request_json("GET", result_path_or_url)
            if status_code == 200:
                return self._unwrap(payload)
            if attempt < self.max_polls - 1:
                time.sleep(self.poll_interval_seconds)
        raise RuntimeError(
            f"Scrapeless job did not complete after {self.max_polls} polls."
        )

    def run_scraper_task(self, *, actor: str, input_payload: dict[str, Any]) -> Any:
        status_code, payload = self._request_json(
            "POST",
            "/api/v1/scraper/request",
            json_body={
                "actor": actor,
                "input": input_payload,
                "async": True,
            },
        )
        if status_code == 200:
            return self._unwrap(payload)

        data = self._unwrap(payload)
        task_id = data.get("taskId") if isinstance(data, dict) else None
        if not task_id:
            raise RuntimeError(
                f"Scrapeless scraper task did not return a taskId: {payload}"
            )
        return self._poll_until_ready(f"/api/v1/scraper/result/{task_id}")

    def run_universal_request(
        self,
        *,
        url: str,
        response_type: str = "markdown",
        headless: bool = True,
        js_render: bool = True,
        js_wait_until: str = "domcontentloaded",
        outputs: list[str] | None = None,
        selector: str | None = None,
        proxy_country: str = "ANY",
    ) -> Any:
        if response_type not in UNIVERSAL_RESPONSE_TYPES:
            allowed = ", ".join(sorted(UNIVERSAL_RESPONSE_TYPES))
            raise ValueError(
                f"Unsupported response_type {response_type!r}; choose one of: {allowed}."
            )
        _validate_universal_response_options(
            response_type=response_type,
            outputs=outputs,
            selector=selector,
        )

        validated_url = validate_target_url(url)
        response: dict[str, Any] = {"type": response_type}
        response_options = _compact_mapping(
            {
                "selector": selector,
                "outputs": outputs,
            }
        )
        if response_options:
            response["options"] = response_options

        status_code, payload = self._request_json(
            "POST",
            "/api/v2/unlocker/request",
            json_body={
                "actor": "unlocker.webunlocker",
                "proxy": {"country": proxy_country},
                "input": {
                    "url": validated_url,
                    "jsRender": {
                        "enabled": js_render,
                        "headless": headless,
                        "waitUntil": js_wait_until,
                        "response": response,
                    },
                },
            },
        )
        if status_code not in {200, 201}:
            raise RuntimeError(f"Unexpected unlocker status code: {status_code}")
        if isinstance(payload, dict) and "code" in payload and payload["code"] != 200:
            raise RuntimeError(
                f"Scrapeless unlocker returned inner code {payload['code']}: {payload}"
            )
        return self._unwrap(payload)

    def run_crawler_scrape(
        self,
        *,
        urls: list[str],
        formats: list[str] | None = None,
        ignore_invalid_urls: bool = False,
    ) -> Any:
        validated_urls = [validate_target_url(url) for url in urls]
        payload = _compact_mapping(
            {
                "formats": formats,
            }
        )
        if len(validated_urls) == 1:
            create_payload = {"url": validated_urls[0], **payload}
            _, created = self._request_json(
                "POST", "/api/v2/crawler/scrape", json_body=create_payload
            )
            task_id = created.get("id") if isinstance(created, dict) else None
            if not task_id:
                return self._unwrap(created)
            return self._poll_crawler_job(f"/api/v1/crawler/scrape/{task_id}")

        create_payload = {
            "urls": validated_urls,
            "ignoreInvalidURLs": ignore_invalid_urls,
            **payload,
        }
        _, created = self._request_json(
            "POST",
            "/api/v2/crawler/scrape/batch",
            json_body=create_payload,
        )
        task_id = created.get("id") if isinstance(created, dict) else None
        if not task_id:
            return self._unwrap(created)
        return self._poll_crawler_job(f"/api/v1/crawler/scrape/batch/{task_id}")

    def _poll_crawler_job(self, result_path_or_url: str) -> Any:
        for attempt in range(self.max_polls):
            _, payload = self._request_json("GET", result_path_or_url)
            status = _crawler_job_status(
                payload,
                in_progress_statuses=SCRAPE_IN_PROGRESS_STATUSES,
            )
            if status == "completed":
                return self._unwrap(payload)
            if attempt < self.max_polls - 1:
                time.sleep(max(self.poll_interval_seconds, 0))
        raise RuntimeError(
            f"Scrapeless crawler job did not complete after {self.max_polls} polls."
        )

    def run_crawler_crawl(
        self,
        *,
        url: str,
        limit: int = 3,
        max_depth: int | None = None,
        formats: list[str] | None = None,
    ) -> Any:
        validated_url = validate_target_url(url)
        _, created = self._request_json(
            "POST",
            "/api/v2/crawler/crawl",
            json_body=_compact_mapping(
                {
                    "url": validated_url,
                    "limit": limit,
                    "maxDepth": max_depth,
                    "scrapeOptions": {"formats": formats or ["markdown"]},
                }
            ),
        )
        task_id = created.get("id") if isinstance(created, dict) else None
        if not task_id:
            return self._unwrap(created)
        return self._poll_crawl_job(f"/api/v1/crawler/crawl/{task_id}")

    def _poll_crawl_job(self, result_path_or_url: str) -> Any:
        for attempt in range(self.max_polls):
            _, payload = self._request_json("GET", result_path_or_url)
            status = _crawler_job_status(
                payload,
                in_progress_statuses=CRAWL_IN_PROGRESS_STATUSES,
            )
            if status == "completed":
                return self._collect_crawl_pages(payload)
            if attempt < self.max_polls - 1:
                time.sleep(max(self.poll_interval_seconds, 0))
        raise RuntimeError(
            f"Scrapeless crawl job did not complete after {self.max_polls} polls."
        )

    def _collect_crawl_pages(self, payload: dict[str, Any]) -> dict[str, Any]:
        all_pages = list(payload.get("data") or [])
        next_page = payload.get("next")
        while next_page:
            _, next_payload = self._request_json("GET", next_page)
            all_pages.extend(next_payload.get("data") or [])
            next_page = next_payload.get("next")
        merged = dict(payload)
        merged["data"] = all_pages
        return merged


def _default_client_factory() -> Callable[[], ScrapelessClient]:
    cached_client: ScrapelessClient | None = None

    def get_client() -> ScrapelessClient:
        nonlocal cached_client
        if cached_client is None:
            cached_client = ScrapelessClient(
                api_key=os.environ.get("SCRAPELESS_API_KEY")
            )
        return cached_client

    return get_client


def build_direct_tools(
    client_factory: Callable[[], ScrapelessClient] | None = None,
) -> dict[str, Any]:
    """Build the full direct-use tool set."""

    get_client = client_factory or _default_client_factory()

    @_named_tool("scrapeless_deepserp_google_search")
    def scrapeless_deepserp_google_search(
        q: str,
        hl: str = "en",
        gl: str = "us",
        google_domain: str = "google.com",
        start: int = 0,
        num: int = 10,
        safe: str | None = None,
        tbm: str | None = None,
    ) -> Any:
        """Search Google through Scrapeless Deep Serp."""

        return get_client().run_scraper_task(
            actor="scraper.google.search",
            input_payload=_compact_mapping(
                {
                    "q": q,
                    "hl": hl,
                    "gl": gl,
                    "google_domain": google_domain,
                    "start": start,
                    "num": num,
                    "safe": safe,
                    "tbm": tbm,
                }
            ),
        )

    @_named_tool("scrapeless_deepserp_google_trends")
    def scrapeless_deepserp_google_trends(
        q: str,
        data_type: str = "related_topics",
        date: str = "today 1-m",
        hl: str = "en",
        tz: str = "420",
        geo: str | None = None,
        cat: str | None = None,
    ) -> Any:
        """Query Google Trends through Scrapeless Deep Serp."""

        return get_client().run_scraper_task(
            actor="scraper.google.trends",
            input_payload=_compact_mapping(
                {
                    "q": q,
                    "data_type": data_type,
                    "date": date,
                    "hl": hl,
                    "tz": tz,
                    "geo": geo,
                    "cat": cat,
                }
            ),
        )

    @_named_tool("scrapeless_universal_scraping")
    def scrapeless_universal_scraping(
        url: str,
        response_type: str = "markdown",
        headless: bool = True,
        js_render: bool = True,
        js_wait_until: str = "domcontentloaded",
        outputs: list[str] | None = None,
        selector: str | None = None,
        proxy_country: str = "ANY",
    ) -> Any:
        """Fetch a public page through Scrapeless Universal Scraping.

        Use outputs only with content responses. Supported output names are
        phone_numbers, headings, images, audios, videos, links, menus, hashtags,
        emails, metadata, tables, and favicon.
        """

        return get_client().run_universal_request(
            url=url,
            response_type=response_type,
            headless=headless,
            js_render=js_render,
            js_wait_until=js_wait_until,
            outputs=outputs,
            selector=selector,
            proxy_country=proxy_country,
        )

    @_named_tool("scrapeless_crawler_scrape")
    def scrapeless_crawler_scrape(
        urls: list[str],
        formats: list[str] | None = None,
        ignore_invalid_urls: bool = False,
    ) -> Any:
        """Scrape one or more public URLs through the Scrapeless crawler API."""

        return get_client().run_crawler_scrape(
            urls=urls,
            formats=formats or ["markdown"],
            ignore_invalid_urls=ignore_invalid_urls,
        )

    @_named_tool("scrapeless_crawler_crawl")
    def scrapeless_crawler_crawl(
        url: str,
        limit: int = 3,
        max_depth: int | None = None,
        formats: list[str] | None = None,
    ) -> Any:
        """Crawl a public site through the Scrapeless crawler API."""

        return get_client().run_crawler_crawl(
            url=url,
            limit=limit,
            max_depth=max_depth,
            formats=formats or ["markdown"],
        )

    return {
        "search": scrapeless_deepserp_google_search,
        "trends": scrapeless_deepserp_google_trends,
        "unlocker": scrapeless_universal_scraping,
        "scrape": scrapeless_crawler_scrape,
        "crawl": scrapeless_crawler_crawl,
    }


def build_agent_tools(
    client_factory: Callable[[], ScrapelessClient] | None = None,
) -> list[Any]:
    """Build the narrow tool set used by the agent example."""

    direct_tools = build_direct_tools(client_factory=client_factory)
    return [
        direct_tools["search"],
        direct_tools["unlocker"],
    ]
