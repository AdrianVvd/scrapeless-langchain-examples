import importlib.util
import io
import os
import pathlib
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "02_react_agent.py"


class FakeTool:
    def __init__(self, name):
        self.name = name
        self.description = f"{name} description"


class FakeAgent:
    def __init__(self, chunks=None):
        self._chunks = chunks or []

    def get_graph(self):
        return types.SimpleNamespace(nodes={"agent", "model", "tools"})

    def stream(self, *_args, **_kwargs):
        yield from self._chunks


class FakeChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def install_import_stubs():
    fake_langchain = types.ModuleType("langchain")
    fake_langchain_agents = types.ModuleType("langchain.agents")
    fake_langchain_agents.create_agent = lambda *args, **kwargs: FakeAgent()
    fake_langchain.tools = types.SimpleNamespace()
    sys.modules["langchain"] = fake_langchain
    sys.modules["langchain.agents"] = fake_langchain_agents

    fake_langchain_openai = types.ModuleType("langchain_openai")
    fake_langchain_openai.ChatOpenAI = FakeChatOpenAI
    sys.modules["langchain_openai"] = fake_langchain_openai

    fake_scrapeless_tools = types.ModuleType("scrapeless_tools")
    fake_scrapeless_tools.build_agent_tools = lambda: [
        FakeTool("scrapeless_deepserp_google_search"),
        FakeTool("scrapeless_universal_scraping"),
    ]
    sys.modules["scrapeless_tools"] = fake_scrapeless_tools


def load_module():
    module_name = "react_agent_under_test"
    for name in [
        module_name,
        "langchain",
        "langchain.agents",
        "langchain_openai",
        "scrapeless_tools",
    ]:
        sys.modules.pop(name, None)

    install_import_stubs()
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class DryRunTests(unittest.TestCase):
    def test_dry_run_constructs_real_agent_graph_without_credentials_or_requests(self):
        module = load_module()
        stdout = io.StringIO()
        tools = [
            FakeTool("scrapeless_deepserp_google_search"),
            FakeTool("scrapeless_universal_scraping"),
        ]
        agent = FakeAgent()

        with mock.patch.object(module, "build_agent_tools", return_value=tools):
            with mock.patch.object(
                module, "create_agent", return_value=agent
            ) as create:
                with mock.patch.dict(os.environ, {}, clear=True):
                    with mock.patch.object(
                        sys, "argv", ["02_react_agent.py", "--dry-run"]
                    ):
                        with redirect_stdout(stdout):
                            exit_code = module.main()

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("dry-run complete", output)
        self.assertIn("scrapeless_deepserp_google_search", output)
        self.assertIn("scrapeless_universal_scraping", output)
        self.assertIn("graph nodes:", output)
        self.assertIn("model", output)
        self.assertIn("tools", output)
        create.assert_called_once()
        self.assertIsInstance(create.call_args.kwargs["model"], FakeChatOpenAI)
        self.assertEqual(
            create.call_args.kwargs["model"].kwargs["api_key"],
            module.DRY_RUN_PLACEHOLDER_API_KEY,
        )
        self.assertEqual(create.call_args.kwargs["tools"], tools)

    def test_dry_run_fails_if_langchain_graph_is_missing_required_nodes(self):
        module = load_module()
        broken_agent = FakeAgent()
        broken_agent.get_graph = lambda: types.SimpleNamespace(nodes={"model"})

        with mock.patch.object(module, "create_agent", return_value=broken_agent):
            with self.assertRaisesRegex(RuntimeError, "tools"):
                with redirect_stdout(io.StringIO()):
                    module.main(["--dry-run"])


class ProviderTests(unittest.TestCase):
    def test_resolve_provider_prefers_openrouter(self):
        module = load_module()
        with mock.patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "router-key",
                "OPENAI_API_KEY": "openai-key",
            },
            clear=True,
        ):
            provider = module.resolve_provider(None)

        self.assertEqual(provider.label, "OpenRouter")
        self.assertEqual(provider.base_url, module.OPENROUTER_BASE_URL)
        self.assertEqual(provider.api_key, "router-key")


class AgentRunTests(unittest.TestCase):
    def test_run_agent_returns_one_when_model_skips_tools(self):
        module = load_module()
        message = types.SimpleNamespace(content="Ungrounded answer", tool_calls=[])
        agent = FakeAgent(chunks=[{"messages": [message]}])
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = module.run_agent(
                agent=agent,
                question="What does the page say?",
            )

        output = stdout.getvalue()
        self.assertEqual(exit_code, 1)
        self.assertIn("Warning: the model answered without calling a tool", output)


if __name__ == "__main__":
    unittest.main()
