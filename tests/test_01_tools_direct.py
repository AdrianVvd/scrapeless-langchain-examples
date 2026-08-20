import importlib.util
import io
import pathlib
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "01_tools_direct.py"


class FakeTool:
    def __init__(self, name, result):
        self.name = name
        self.description = f"{name} description"
        self._result = result
        self.invocations = []

    def invoke(self, payload):
        self.invocations.append(payload)
        return self._result


def install_import_stubs():
    fake_scrapeless_tools = types.ModuleType("scrapeless_tools")
    fake_scrapeless_tools.build_direct_tools = lambda: {
        "search": FakeTool("scrapeless_deepserp_google_search", {"ok": True}),
        "trends": FakeTool("scrapeless_deepserp_google_trends", {"ok": True}),
        "unlocker": FakeTool("scrapeless_universal_scraping", "page body"),
        "scrape": FakeTool("scrapeless_crawler_scrape", {"data": [{"url": "https://example.com"}]}),
        "crawl": FakeTool("scrapeless_crawler_crawl", {"data": [{"url": "https://example.com"}]}),
    }
    sys.modules["scrapeless_tools"] = fake_scrapeless_tools


def load_module():
    module_name = "tools_direct_under_test"
    for name in [module_name, "scrapeless_tools"]:
        sys.modules.pop(name, None)

    install_import_stubs()
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class DirectToolsTests(unittest.TestCase):
    def test_unknown_tool_fails_with_helpful_message(self):
        module = load_module()

        with mock.patch.object(sys, "argv", ["01_tools_direct.py", "--only", "bogus"]):
            with self.assertRaises(SystemExit) as ctx:
                module.main()

        self.assertIn("Unknown tool(s): bogus", str(ctx.exception))

    def test_selected_tool_runs_and_reports_output(self):
        module = load_module()
        stdout = io.StringIO()

        with mock.patch.object(sys, "argv", ["01_tools_direct.py", "--only", "search"]):
            with redirect_stdout(stdout):
                exit_code = module.main()

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("=== search ===", output)
        self.assertIn("1/1 tools returned data", output)


if __name__ == "__main__":
    unittest.main()
