from __future__ import annotations

from dataclasses import replace
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
from cli_harness.rate_limiter import RateBucket
from codex.harness import CodexHarness
from codex.setups import Deployment, ModelSetup, SecondModel, SetupId, switching_to
from e2e_config import unique_marker
from e2e_metadata import Provider
from lifecycle import ResourceManager
from models import LiteLLMParamsBody
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

HIGH_EFFORT: Final = ("--config", 'model_reasoning_effort="high"')
BEDROCK_REGION: Final = "us-east-1"
TERRA_ON_OPENAI: Final = SecondModel(
    LiteLLMParamsBody(model="openai/gpt-6.1-terra", api_key="os.environ/OPENAI_API_KEY"),
    RateBucket.OPENAI,
    Provider.OPENAI,
)
SWITCH_TO: Final[Mapping[SetupId, SecondModel]] = MappingProxyType(
    {
        "bedrock_mantle": SecondModel(
            LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-6.1-terra", aws_region_name=BEDROCK_REGION),
            RateBucket.BEDROCK_MANTLE,
            Provider.BEDROCK_MANTLE,
        ),
        "bedrock_runtime": SecondModel(
            LiteLLMParamsBody(model="bedrock/global.openai.gpt-6.1-terra", aws_region_name=BEDROCK_REGION),
            RateBucket.BEDROCK_CONVERSE,
            Provider.BEDROCK,
        ),
        "azure_openai": TERRA_ON_OPENAI,
        "openai": TERRA_ON_OPENAI,
        "claude_bedrock": SecondModel(
            LiteLLMParamsBody(model="bedrock/us.anthropic.claude-haiku-5-5", aws_region_name=BEDROCK_REGION),
            RateBucket.BEDROCK_CONVERSE,
            Provider.BEDROCK,
        ),
        "vertex_ai": SecondModel(
            LiteLLMParamsBody(
                model="vertex_ai/gemini-4-hydrogen",
                vertex_project="os.environ/VERTEXAI_PROJECT",
                vertex_location="global",
                vertex_credentials="os.environ/VERTEXAI_CREDENTIALS",
            ),
            RateBucket.VERTEX_AI,
            Provider.VERTEX_AI,
        ),
        "claude_azure_ai": SecondModel(
            LiteLLMParamsBody(model="anthropic/claude-haiku-5-5", api_key="os.environ/ANTHROPIC_API_KEY"),
            RateBucket.ANTHROPIC,
            Provider.ANTHROPIC,
        ),
    }
)


@pytest.fixture
def second_model(second: SecondModel, proxy: ProxyClient, resources: ResourceManager) -> str:
    return _register(proxy, resources, second.litellm_params)


@pytest.fixture
def setup(deployment: Deployment, second_model: str, proxy: ProxyClient, resources: ResourceManager) -> ModelSetup:
    model: Final = _register(proxy, resources, deployment.litellm_params)
    return ModelSetup(
        model=model,
        rate_bucket=deployment.rate_bucket,
        api_key=resources.key(models=[model, second_model], user_id=None),
    )


def _register(proxy: ProxyClient, resources: ResourceManager, params: LiteLLMParamsBody) -> str:
    model: Final = f"e2e-codex-{unique_marker()}"
    model_id: Final = proxy.create_model(model, params, provider_live=True)
    resources.defer(lambda: proxy.delete_model(model_id))
    return model


@pytest.mark.parametrize(("deployment", "second"), switching_to(SWITCH_TO))
class TestCodexSwitchModel:
    def test_remembers_a_value_after_resuming_on_another_model(
        self, codex: CodexHarness, setup: ModelSetup, second: SecondModel, second_model: str
    ) -> None:
        marker: Final = unique_marker()
        workspace: Final = codex.new_workspace(files={"secret.txt": marker})
        first: Final = codex.exec_with_flags(
            "Run `cat secret.txt`. Remember the value it prints, then work out how many of its characters are digits"
            " and reply with that count.",
            model=setup.model,
            cwd=workspace,
            flags=HIGH_EFFORT,
        )
        assert first.thread_id is not None, first
        assert any(marker in command.output for command in first.commands), first
        assert first.usage is not None and first.usage.reasoning_output_tokens > 0, first
        (workspace / "secret.txt").unlink()
        second_turn: Final = replace(codex, rate_bucket=second.rate_bucket).resume(
            first.thread_id,
            "What value did secret.txt print earlier? Reply with just that value.",
            model=second_model,
            cwd=workspace,
            flags=HIGH_EFFORT,
        )
        assert second_turn.exit_code == 0, second_turn
        assert codex.turn_models(first.thread_id) == (setup.model, second_model), second_turn
        assert marker in second_turn.answer, second_turn
