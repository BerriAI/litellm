from __future__ import annotations

import json
import os
from typing import Final

import pytest

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_CHILD_TIMEOUT: Final = 120.0

_SHARED_PROVIDER_PACKAGES: Final = frozenset(
    {"base", "base_llm", "custom_httpx", "custom_llm", "openai", "openai_like"}
)

_REPORT: Final = (
    "import json, sys\n"
    "print(json.dumps({\n"
    "    'modules': sum(name == 'litellm' or name.startswith('litellm.') for name in sys.modules),\n"
    "    'providers': sorted({name.split('.')[2] for name in sys.modules if name.startswith('litellm.llms.')}),\n"
    "    'integrations': sorted(name for name in sys.modules if name.startswith('litellm.integrations.')),\n"
    "    'router': 'litellm.router' in sys.modules,\n"
    "    'utils': 'litellm.utils' in sys.modules,\n"
    "    'aiohttp': 'aiohttp' in sys.modules,\n"
    "    'proxy': sorted(name for name in sys.modules if name.startswith('litellm.proxy.')),\n"
    "}))\n"
)


def _completion(model: str) -> str:
    return (
        "import litellm\n"
        f"response = litellm.completion(model={model!r}, messages=[{{'role': 'user', 'content': 'hi'}}],"
        " mock_response='budget')\n"
        "assert response.choices[0].message.content == 'budget'\n"
    )


def _loaded_by(script: str) -> dict[str, object]:
    env: Final = {
        **os.environ,
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
        "AWS_ACCESS_KEY_ID": "unused",
        "AWS_SECRET_ACCESS_KEY": "unused",
        "AWS_REGION_NAME": "us-east-1",
        "LITELLM_LAZY_LOADING": "1",
    }
    env.pop("LITELLM_DISABLE_LAZY_LOADING", None)
    result: Final = run_child_interpreter(script + _REPORT, env=env, timeout=_CHILD_TIMEOUT)
    assert result.returncode == 0, (
        f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    report: Final[dict[str, object]] = json.loads(result.stdout.strip().splitlines()[-1])
    return report


def test_bare_import_loads_no_provider_no_integration_and_no_router() -> None:
    report: Final = _loaded_by("import litellm\n")
    assert report["providers"] == []
    assert report["integrations"] == []
    assert report["router"] is False
    assert report["proxy"] == []
    assert isinstance(report["modules"], int) and report["modules"] <= 40


def test_adopting_a_refreshed_cost_map_before_any_call_does_not_load_utils() -> None:
    report: Final = _loaded_by(
        "import litellm\n"
        "from litellm.litellm_core_utils.get_model_cost_map import adopt_model_cost_map\n"
        "assert adopt_model_cost_map(dict(litellm.model_cost)) > 0\n"
    )
    assert report["utils"] is False
    assert report["providers"] == []


@pytest.mark.parametrize(
    ("model", "provider_packages", "module_budget"),
    (
        ("gpt-4o-mini", frozenset({"anthropic"}), 445),
        ("anthropic/claude-haiku-4-5", frozenset({"anthropic", "bedrock"}), 460),
        ("bedrock/anthropic.claude-haiku-4-5-20251001-v1:0", frozenset({"anthropic", "bedrock", "mistral"}), 470),
    ),
    ids=("openai", "anthropic", "bedrock"),
)
def test_first_completion_stays_within_its_module_and_provider_budget(
    model: str, provider_packages: frozenset[str], module_budget: int
) -> None:
    report: Final = _loaded_by(_completion(model))
    providers: Final = report["providers"]
    assert isinstance(providers, list)
    unexpected: Final = sorted(set(providers) - _SHARED_PROVIDER_PACKAGES - provider_packages)
    assert unexpected == [], f"{model} loaded provider packages it does not use: {unexpected}"
    assert report["router"] is False
    assert report["aiohttp"] is False, f"a synchronous {model} completion imported aiohttp"
    assert isinstance(report["modules"], int)
    assert report["modules"] <= module_budget, (
        f"{model} loaded {report['modules']} litellm modules, over the budget of {module_budget}."
        " Find the new import with `python -X importtime` and keep it off the completion path"
    )


def test_async_completion_after_a_sync_one_still_gets_the_aiohttp_handler_and_closes_its_session() -> None:
    report: Final = _loaded_by(
        _completion("gpt-4o-mini")
        + "import asyncio\n"
        "async def main():\n"
        "    session = litellm.base_llm_aiohttp_handler._get_async_client_session()\n"
        "    await litellm.close_litellm_async_clients()\n"
        "    assert session.closed\n"
        "asyncio.run(main())\n"
    )
    assert report["aiohttp"] is True
