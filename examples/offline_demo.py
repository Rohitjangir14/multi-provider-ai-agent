"""Check provider dispatch, metrics, and CLI output without API calls."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def run_demo():
    from typer.testing import CliRunner

    from ai_agent import AIAgent
    from ai_agent.cli import app
    from ai_agent.providers import ProviderFactory
    from ai_agent.providers.base import BaseProvider

    class DemoProvider(BaseProvider):
        def generate(self, prompt, **kwargs):
            return {
                "content": f"Offline response: {prompt}",
                "model": "demo",
                "provider": "demo",
                "usage": {"total_tokens": 3},
                "raw_response": {},
            }

    ProviderFactory.register_provider("demo", DemoProvider)
    agent = AIAgent(providers=["demo"])
    result = asyncio.run(agent.ask_async("hello"))
    assert result["results"]["demo"]["response"]["content"] == "Offline response: hello"
    assert agent.get_metrics()["successful_requests"] == 1

    runner = CliRunner()
    result = runner.invoke(app, ["ask", "hello", "--provider", "demo"])
    assert result.exit_code == 0, result.exception
    assert "Offline response: hello" in result.output
    print("Verified provider dispatch, request metrics, and CLI output.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ["AI_AGENT_CONFIG_DIR"] = str(root)
        os.environ["AI_AGENT_DATA_DIR"] = str(root / "data")
        os.environ["AI_AGENT_TEMP_DIR"] = str(root / "cache")
        run_demo()
