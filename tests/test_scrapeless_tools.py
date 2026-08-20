import importlib.util
import json
import os
import pathlib
import socket
import subprocess
import sys
import types
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scrapeless_tools.py"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
README_PATH = ROOT / "README.md"
PUBLIC_DNS_ANSWERS = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
    (
        socket.AF_INET6,
        socket.SOCK_STREAM,
        6,
        "",
        ("2606:2800:220:1:248:1893:25c8:1946", 0, 0, 0),
    ),
]


class FakeResponse:
    def __init__(self, status_code, payload, *, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {"Content-Type": "application/json"}
        self.text = str(payload)

    def json(self):
        return self._payload


class FakeHttpClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self._responses.pop(0)


class FakeStructuredTool:
    def __init__(self, func, name=None):
        self._func = func
        self.name = name or func.__name__
        self.description = (func.__doc__ or "").strip()

    def invoke(self, payload):
        return self._func(**payload)


def fake_tool(*decorator_args, **decorator_kwargs):
    if decorator_args and callable(decorator_args[0]) and not decorator_kwargs:
        return FakeStructuredTool(decorator_args[0])

    def decorator(func):
        return FakeStructuredTool(func, name=decorator_kwargs.get("name"))

    return decorator


def install_import_stubs():
    fake_langchain = types.ModuleType("langchain")
    fake_tools = types.ModuleType("langchain.tools")
    fake_tools.tool = fake_tool
    fake_langchain.tools = fake_tools
    sys.modules["langchain"] = fake_langchain
    sys.modules["langchain.tools"] = fake_tools

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = object
    fake_httpx.TimeoutException = RuntimeError
    fake_httpx.HTTPError = RuntimeError
    sys.modules["httpx"] = fake_httpx


def load_module():
    module_name = "scrapeless_tools_under_test"
    for name in [module_name, "langchain", "langchain.tools", "httpx"]:
        sys.modules.pop(name, None)

    install_import_stubs()
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class RequirementsTests(unittest.TestCase):
    def test_requirements_pin_modern_langchain_stack(self):
        requirements = REQUIREMENTS_PATH.read_text(encoding="utf-8")

        self.assertIn("langchain==1.3.15", requirements)
        self.assertIn("langchain-core==1.6.0", requirements)
        self.assertIn("langchain-openai==1.6.0", requirements)
        self.assertIn("openai==3.3.1", requirements)
        self.assertIn("httpx==0.28.1", requirements)
        self.assertNotIn("langchain-scrapeless", requirements)


class DocumentationTests(unittest.TestCase):
    def test_readme_requires_python_310_or_newer(self):
        readme = README_PATH.read_text(encoding="utf-8")

        self.assertIn("Python 3.10+", readme)
        self.assertNotIn("Python 3.9+", readme)

    def test_readme_describes_real_graph_dry_run(self):
        readme = README_PATH.read_text(encoding="utf-8")

        self.assertIn(
            "constructs and inspects the real LangChain 1.x agent graph", readme
        )
        self.assertNotIn("It only prints the tool surface", readme)

    def test_readme_covers_use_cases_setup_outputs_and_official_resources(self):
        readme = README_PATH.read_text(encoding="utf-8")

        required_text = (
            "## Use cases",
            "Research agents",
            "RAG ingestion",
            "Competitive monitoring",
            "Grounded answers",
            "git clone https://github.com/AdrianVvd/scrapeless-langchain-examples.git",
            "[create or retrieve a Scrapeless API key](https://app.scrapeless.com/landing/guide)",
            "## Expected output",
            "graph nodes: __end__, __start__, model, tools",
            "Live API and model output varies",
            "results/tools-output.json",
            "historical sample",
            "[Scrapeless website](https://www.scrapeless.com/en/)",
            "[Universal Scraping API](https://www.scrapeless.com/en/product/universal-scraping-api)",
            "[API reference](https://apidocs.scrapeless.com/api-12948840)",
            "[Scrapeless blog](https://www.scrapeless.com/en/blog)",
        )
        for expected in required_text:
            with self.subTest(expected=expected):
                self.assertIn(expected, readme)


class UrlValidationTests(unittest.TestCase):
    def test_validate_target_url_rejects_local_network_targets(self):
        module = load_module()

        with self.assertRaises(ValueError):
            module.validate_target_url("http://127.0.0.1/admin")
        with self.assertRaises(ValueError):
            module.validate_target_url("http://localhost:8000")
        with self.assertRaises(ValueError):
            module.validate_target_url("http://intranet/path")

    def test_validate_target_url_accepts_public_https_targets(self):
        module = load_module()

        with mock.patch(
            "socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS
        ) as resolver:
            self.assertEqual(
                module.validate_target_url("https://example.com/docs"),
                "https://example.com/docs",
            )

        resolver.assert_called_once_with(
            "example.com",
            None,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )

    def test_validate_target_url_rejects_legacy_numeric_loopback_forms(self):
        module = load_module()
        loopback_answer = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
        ]

        for target in (
            "http://127.1/admin",
            "http://0177.0.0.1/admin",
            "http://0x7f.0.0.1/admin",
        ):
            with self.subTest(target=target):
                with mock.patch("socket.getaddrinfo", return_value=loopback_answer):
                    with self.assertRaises(ValueError):
                        module.validate_target_url(target)

    def test_validate_target_url_rejects_any_private_dns_answer(self):
        module = load_module()
        rebinding_answers = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::123", 0, 0, 0)),
        ]

        with mock.patch("socket.getaddrinfo", return_value=rebinding_answers):
            with self.assertRaises(ValueError):
                module.validate_target_url("https://rebind.example/path")

    def test_validate_target_url_fails_closed_when_dns_lookup_fails(self):
        module = load_module()

        with mock.patch("socket.getaddrinfo", side_effect=socket.gaierror("not found")):
            with self.assertRaises(ValueError):
                module.validate_target_url("https://missing.example/path")

    def test_validate_target_url_rejects_out_of_range_port_before_dns(self):
        module = load_module()

        with mock.patch("socket.getaddrinfo") as resolver:
            with self.assertRaisesRegex(ValueError, "port"):
                module.validate_target_url("https://example.com:99999/path")

        resolver.assert_not_called()


class ClientTests(unittest.TestCase):
    def test_default_http_client_disables_redirect_following(self):
        module = load_module()
        fake_http = FakeHttpClient([])

        with mock.patch.object(
            module.httpx, "Client", return_value=fake_http
        ) as factory:
            client = module.ScrapelessClient(api_key="test-key")
            self.assertIs(client._client(), fake_http)

        factory.assert_called_once_with(
            timeout=module.DEFAULT_TIMEOUT_SECONDS,
            follow_redirects=False,
        )

    def test_build_url_rejects_cross_origin_urls_after_joining(self):
        module = load_module()
        client = module.ScrapelessClient(api_key="test-key")

        for pagination_url in (
            "HTTPS://evil.example/api/v1/results/next",
            "//evil.example/api/v1/results/next",
            "http://api.scrapeless.com/api/v1/results/next",
            "https://api.scrapeless.com:0/api/v1/results/next",
            "https://api.scrapeless.com:444/api/v1/results/next",
        ):
            with self.subTest(pagination_url=pagination_url):
                with self.assertRaises(RuntimeError):
                    client._build_url(pagination_url)

    def test_build_url_accepts_normalized_same_origin_urls(self):
        module = load_module()
        client = module.ScrapelessClient(api_key="test-key")

        self.assertEqual(
            client._build_url("HTTPS://API.SCRAPELESS.COM:443/api/v1/results/next"),
            "https://API.SCRAPELESS.COM:443/api/v1/results/next",
        )
        self.assertEqual(
            client._build_url("/api/v1/results/next"),
            "https://api.scrapeless.com/api/v1/results/next",
        )

    def test_redirect_response_is_rejected_without_replaying_api_token(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [
                FakeResponse(
                    302,
                    {"redirect": True},
                    headers={"Location": "https://evil.example/collect"},
                ),
                FakeResponse(200, {"data": {"unexpected": True}}),
            ]
        )
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)

        with self.assertRaisesRegex(RuntimeError, "redirect status 302"):
            client._request_json("GET", "/api/v1/results/next")

        self.assertEqual(len(fake_http.calls), 1)
        self.assertEqual(
            fake_http.calls[0][1], "https://api.scrapeless.com/api/v1/results/next"
        )
        self.assertEqual(fake_http.calls[0][2]["headers"]["x-api-token"], "test-key")
        self.assertFalse(fake_http.calls[0][2]["follow_redirects"])

    def test_run_scraper_task_polls_until_result_is_ready(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [
                FakeResponse(201, {"taskId": "task-1"}),
                FakeResponse(200, {"data": {"organic_results": [{"title": "x"}]}}),
            ]
        )
        client = module.ScrapelessClient(
            api_key="test-key",
            http_client=fake_http,
            poll_interval_seconds=0,
            max_polls=2,
        )

        result = client.run_scraper_task(
            actor="scraper.google.search",
            input_payload={"q": "scrapeless"},
        )

        self.assertEqual(result, {"organic_results": [{"title": "x"}]})
        self.assertEqual(fake_http.calls[0][0], "POST")
        self.assertIn("/api/v1/scraper/request", fake_http.calls[0][1])
        self.assertEqual(
            fake_http.calls[0][2]["json"]["actor"],
            "scraper.google.search",
        )
        self.assertTrue(fake_http.calls[0][2]["json"]["async"])
        self.assertEqual(fake_http.calls[1][0], "GET")
        self.assertIn("/api/v1/scraper/result/task-1", fake_http.calls[1][1])

    def test_universal_tool_posts_exact_v2_js_render_body_and_validates_dns_once(self):
        module = load_module()
        fake_http = FakeHttpClient([FakeResponse(200, {"code": 200, "data": "# ok"})])
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)
        tool = module.build_direct_tools(client_factory=lambda: client)["unlocker"]

        with mock.patch(
            "socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS
        ) as resolver:
            result = tool.invoke(
                {
                    "url": "https://example.com/article",
                    "response_type": "markdown",
                    "headless": False,
                    "js_render": True,
                    "js_wait_until": "load",
                    "selector": "main.article",
                    "proxy_country": "US",
                }
            )

        self.assertEqual(result, "# ok")
        self.assertEqual(fake_http.calls[0][0], "POST")
        self.assertEqual(
            fake_http.calls[0][1],
            "https://api.scrapeless.com/api/v2/unlocker/request",
        )
        self.assertEqual(
            fake_http.calls[0][2]["json"],
            {
                "actor": "unlocker.webunlocker",
                "proxy": {"country": "US"},
                "input": {
                    "url": "https://example.com/article",
                    "jsRender": {
                        "enabled": True,
                        "headless": False,
                        "waitUntil": "load",
                        "response": {
                            "type": "markdown",
                            "options": {"selector": "main.article"},
                        },
                    },
                },
            },
        )
        resolver.assert_called_once_with(
            "example.com",
            None,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )

    def test_universal_content_output_is_nested_and_empty_options_are_omitted(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [
                FakeResponse(200, {"code": 200, "data": "[]"}),
                FakeResponse(200, {"code": 200, "data": "<html></html>"}),
            ]
        )
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)
        tool = module.build_direct_tools(client_factory=lambda: client)["unlocker"]

        with mock.patch("socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS):
            tool.invoke(
                {
                    "url": "https://example.com/contact",
                    "response_type": "content",
                    "outputs": ["phone_numbers", "emails"],
                }
            )
            tool.invoke(
                {
                    "url": "https://example.com",
                    "response_type": "html",
                }
            )

        content_response = fake_http.calls[0][2]["json"]["input"]["jsRender"][
            "response"
        ]
        self.assertEqual(
            content_response,
            {
                "type": "content",
                "options": {"outputs": ["phone_numbers", "emails"]},
            },
        )
        html_response = fake_http.calls[1][2]["json"]["input"]["jsRender"]["response"]
        self.assertEqual(html_response, {"type": "html"})

    def test_universal_options_fail_fast_on_unsupported_combinations(self):
        module = load_module()
        fake_http = FakeHttpClient([])
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)
        tool = module.build_direct_tools(client_factory=lambda: client)["unlocker"]
        expected_outputs = frozenset(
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

        self.assertEqual(module.UNIVERSAL_CONTENT_OUTPUTS, expected_outputs)
        invalid_payloads = (
            (
                {"response_type": "content", "outputs": "emails"},
                "outputs must be a list",
            ),
            (
                {"response_type": "markdown", "outputs": ["emails"]},
                "only supported when response_type='content'",
            ),
            (
                {"response_type": "content", "outputs": ["json"]},
                "Unsupported content output",
            ),
            (
                {"response_type": "network", "selector": "main"},
                "selector is not supported",
            ),
            (
                {"response_type": "content", "selector": "main"},
                "selector is not supported",
            ),
        )

        with mock.patch("socket.getaddrinfo") as resolver:
            for extra_args, expected_error in invalid_payloads:
                with self.subTest(extra_args=extra_args):
                    with self.assertRaisesRegex(ValueError, expected_error):
                        tool.invoke({"url": "https://example.com", **extra_args})

        resolver.assert_not_called()
        self.assertEqual(fake_http.calls, [])

    def test_universal_response_type_rejects_values_outside_documented_set(self):
        module = load_module()
        documented_types = frozenset(
            {"html", "plaintext", "markdown", "png", "jpeg", "network", "content"}
        )
        fake_http = FakeHttpClient(
            [FakeResponse(200, {"code": 200, "data": "ok"}) for _ in documented_types]
        )
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)
        tool = module.build_direct_tools(client_factory=lambda: client)["unlocker"]

        self.assertEqual(module.UNIVERSAL_RESPONSE_TYPES, documented_types)
        with mock.patch("socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS):
            for response_type in documented_types:
                with self.subTest(response_type=response_type):
                    tool.invoke(
                        {
                            "url": "https://example.com",
                            "response_type": response_type,
                        }
                    )

        self.assertEqual(
            {
                call[2]["json"]["input"]["jsRender"]["response"]["type"]
                for call in fake_http.calls
            },
            documented_types,
        )

        invalid_http = FakeHttpClient([])
        invalid_client = module.ScrapelessClient(
            api_key="test-key",
            http_client=invalid_http,
        )
        invalid_tool = module.build_direct_tools(client_factory=lambda: invalid_client)[
            "unlocker"
        ]
        with self.assertRaisesRegex(ValueError, "response_type"):
            invalid_tool.invoke(
                {
                    "url": "https://example.com",
                    "response_type": "json",
                }
            )

        self.assertEqual(invalid_http.calls, [])

    def test_universal_response_rejects_non_success_inner_code(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [FakeResponse(200, {"code": 429, "data": "rate limited"})]
        )
        client = module.ScrapelessClient(api_key="test-key", http_client=fake_http)

        with mock.patch("socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS):
            with self.assertRaisesRegex(RuntimeError, "code 429"):
                client.run_universal_request(
                    url="https://example.com",
                    response_type="html",
                )

    def test_run_crawler_scrape_uses_v2_submit_and_v1_status(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [
                FakeResponse(200, {"id": "scrape-1"}),
                FakeResponse(
                    200,
                    {"status": "completed", "data": [{"url": "https://example.com"}]},
                ),
            ]
        )
        client = module.ScrapelessClient(
            api_key="test-key",
            http_client=fake_http,
            poll_interval_seconds=0,
            max_polls=2,
        )

        with mock.patch("socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS):
            result = client.run_crawler_scrape(
                urls=["https://example.com"],
                formats=["markdown"],
            )

        self.assertEqual(result, [{"url": "https://example.com"}])
        self.assertEqual(fake_http.calls[0][0], "POST")
        self.assertIn("/api/v2/crawler/scrape", fake_http.calls[0][1])
        self.assertEqual(fake_http.calls[1][0], "GET")
        self.assertIn("/api/v1/crawler/scrape/scrape-1", fake_http.calls[1][1])

    def test_run_crawler_crawl_uses_v2_submit_and_scrape_options(self):
        module = load_module()
        fake_http = FakeHttpClient(
            [
                FakeResponse(200, {"id": "crawl-1"}),
                FakeResponse(
                    200,
                    {
                        "status": "completed",
                        "data": [{"url": "https://example.com/docs"}],
                    },
                ),
            ]
        )
        client = module.ScrapelessClient(
            api_key="test-key",
            http_client=fake_http,
            poll_interval_seconds=0,
            max_polls=2,
        )

        with mock.patch("socket.getaddrinfo", return_value=PUBLIC_DNS_ANSWERS):
            result = client.run_crawler_crawl(
                url="https://example.com/docs",
                limit=4,
                formats=["markdown"],
            )

        self.assertEqual(result["data"], [{"url": "https://example.com/docs"}])
        self.assertEqual(fake_http.calls[0][0], "POST")
        self.assertIn("/api/v2/crawler/crawl", fake_http.calls[0][1])
        self.assertEqual(
            fake_http.calls[0][2]["json"]["scrapeOptions"],
            {"formats": ["markdown"]},
        )
        self.assertEqual(fake_http.calls[1][0], "GET")
        self.assertIn("/api/v1/crawler/crawl/crawl-1", fake_http.calls[1][1])

    def test_crawler_pollers_only_return_explicit_completed_success(self):
        module = load_module()

        for poller_name in ("_poll_crawler_job", "_poll_crawl_job"):
            fake_http = FakeHttpClient(
                [
                    FakeResponse(200, {"status": "scraping", "success": True}),
                    FakeResponse(
                        200,
                        {
                            "status": "completed",
                            "success": True,
                            "error": None,
                            "data": [{"url": "https://example.com"}],
                        },
                    ),
                ]
            )
            client = module.ScrapelessClient(
                api_key="test-key",
                http_client=fake_http,
                poll_interval_seconds=0,
                max_polls=2,
            )

            with self.subTest(poller=poller_name):
                result = getattr(client, poller_name)("/status/job-1")
                if poller_name == "_poll_crawler_job":
                    self.assertEqual(result, [{"url": "https://example.com"}])
                else:
                    self.assertEqual(result["data"], [{"url": "https://example.com"}])
                self.assertEqual(len(fake_http.calls), 2)

    def test_crawl_poller_waits_for_all_supported_transitional_statuses(self):
        module = load_module()
        expected_statuses = frozenset(
            {"active", "paused", "pending", "queued", "waiting", "scraping"}
        )

        self.assertEqual(module.CRAWL_IN_PROGRESS_STATUSES, expected_statuses)
        for status in expected_statuses:
            fake_http = FakeHttpClient(
                [
                    FakeResponse(200, {"status": status, "success": True}),
                    FakeResponse(
                        200,
                        {
                            "status": "completed",
                            "success": True,
                            "data": [{"url": "https://example.com"}],
                        },
                    ),
                ]
            )
            client = module.ScrapelessClient(
                api_key="test-key",
                http_client=fake_http,
                poll_interval_seconds=0,
                max_polls=2,
            )

            with self.subTest(status=status):
                result = client._poll_crawl_job("/status/job-1")
                self.assertEqual(result["data"], [{"url": "https://example.com"}])
                self.assertEqual(len(fake_http.calls), 2)

    def test_crawler_pollers_reject_errors_and_non_success_terminal_states(self):
        module = load_module()
        failure_payloads = (
            {"status": "completed", "success": False, "data": []},
            {"status": "completed", "success": True, "error": "upstream failed"},
            {"status": "failed", "success": True},
            {"status": "cancelled", "success": True},
            {"status": "unexpected", "success": True},
            {"success": True, "data": []},
        )

        for poller_name in ("_poll_crawler_job", "_poll_crawl_job"):
            for payload in failure_payloads:
                fake_http = FakeHttpClient([FakeResponse(200, payload)])
                client = module.ScrapelessClient(
                    api_key="test-key",
                    http_client=fake_http,
                    poll_interval_seconds=0,
                    max_polls=1,
                )

                with self.subTest(poller=poller_name, payload=payload):
                    with self.assertRaises(RuntimeError):
                        getattr(client, poller_name)("/status/job-1")
                    self.assertEqual(len(fake_http.calls), 1)

    def test_scrape_poller_rejects_crawl_only_transitional_statuses(self):
        module = load_module()

        for status in {"active", "paused", "pending", "queued", "waiting"}:
            fake_http = FakeHttpClient(
                [FakeResponse(200, {"status": status, "success": True})]
            )
            client = module.ScrapelessClient(
                api_key="test-key",
                http_client=fake_http,
                poll_interval_seconds=0,
                max_polls=1,
            )

            with self.subTest(status=status):
                with self.assertRaises(RuntimeError):
                    client._poll_crawler_job("/status/job-1")


class ToolFactoryTests(unittest.TestCase):
    def test_tool_factories_expose_expected_names(self):
        module = load_module()

        direct_tools = module.build_direct_tools()
        self.assertEqual(
            set(direct_tools),
            {"search", "trends", "unlocker", "scrape", "crawl"},
        )
        self.assertEqual(
            [tool.name for tool in module.build_agent_tools()],
            [
                "scrapeless_deepserp_google_search",
                "scrapeless_universal_scraping",
            ],
        )

    def test_installed_tool_json_schema_declares_outputs_as_string_array(self):
        environment = os.environ.copy()
        for name in ("SCRAPELESS_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
            environment.pop(name, None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        script = """
import json
from scrapeless_tools import build_direct_tools

tool = build_direct_tools()["unlocker"]
print(json.dumps(tool.args_schema.model_json_schema()["properties"]["outputs"]))
"""

        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs_schema = json.loads(completed.stdout)
        array_options = [
            option
            for option in outputs_schema.get("anyOf", [outputs_schema])
            if option.get("type") == "array"
        ]

        self.assertEqual(len(array_options), 1)
        self.assertEqual(array_options[0]["items"], {"type": "string"})
        self.assertFalse(
            any(
                option.get("type") == "string"
                for option in outputs_schema.get("anyOf", [])
            )
        )


if __name__ == "__main__":
    unittest.main()
