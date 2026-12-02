from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pytest
from codex.harness import CodexHarness
from codex.setups import Deployment, ModelSetup, with_fallbacks
from e2e_config import unique_marker
from lifecycle import ResourceManager
from models import LiteLLMParamsBody, ModelInfoBody, ModelNewBody, SpendLogRow
from proxy_client import ProxyClient

pytestmark = [pytest.mark.e2e, pytest.mark.encrypted_content_affinity_stack]

UNREACHABLE: Final = "http://127.0.0.1:9"
SHORTER_THAN_PROPAGATION: Final = 5.0
HIGH_EFFORT: Final = ("--config", 'model_reasoning_effort="high"')


@dataclass(frozen=True, slots=True)
class DeploymentPair:
    model: str
    first_id: str
    second_id: str


@pytest.fixture
def pair(
    deployment: Deployment, fallback: Deployment, proxy: ProxyClient, resources: ResourceManager
) -> DeploymentPair:
    model: Final = f"e2e-codex-{unique_marker()}"
    first_id: Final = _register(proxy, model, _first_in_line(deployment))
    resources.defer(lambda: proxy.delete_model(first_id))
    second_id: Final = _register(proxy, model, fallback.litellm_params.model_copy(update={"order": 2}))
    resources.defer(lambda: proxy.delete_model(second_id))
    return DeploymentPair(model=model, first_id=first_id, second_id=second_id)


@pytest.fixture
def setup(deployment: Deployment, pair: DeploymentPair, resources: ResourceManager) -> ModelSetup:
    return ModelSetup(
        model=pair.model,
        rate_bucket=deployment.rate_bucket,
        api_key=resources.key(models=[pair.model], user_id=None),
    )


def _puzzle(code: str) -> str:
    numbers: Final = tuple(100 + int(unique_marker()[:4], 16) % 900 for _ in range(3))
    return "\n".join((*map(str, numbers), f"code: {code}")) + "\n"


def _solve(name: str) -> str:
    return (
        f"Run `cat {name}` and no other command, then work out the sum of the squares of the numbers it printed"
        " yourself."
    )


def _first_in_line(deployment: Deployment) -> LiteLLMParamsBody:
    return deployment.litellm_params.model_copy(update={"order": 1, "cooldown_time": SHORTER_THAN_PROPAGATION})


def _register(proxy: ProxyClient, model: str, params: LiteLLMParamsBody, model_id: str | None = None) -> str:
    return proxy.register_model(
        ModelNewBody(model_name=model, litellm_params=params, model_info=ModelInfoBody(id=model_id)),
        provider_live=True,
    )


def _replace(proxy: ProxyClient, pair: DeploymentPair, params: LiteLLMParamsBody) -> None:
    proxy.delete_model(pair.first_id)
    _ = _register(proxy, pair.model, params, pair.first_id)


def _await_served(proxy: ProxyClient, setup: ModelSetup, model_id: str, *, more_than: int = 0) -> int:
    rows: Final = proxy.poll_logs_for_key(setup.api_key, predicate=lambda rows: _served(rows, model_id) > more_than)
    served: Final = _served(rows, model_id)
    assert served > more_than, f"deployment {model_id} answered {served} requests, expected over {more_than}: {rows}"
    return served


def _served(rows: list[SpendLogRow], model_id: str) -> int:
    return sum(row.status == "success" and row.model_id == model_id for row in rows)


@pytest.mark.parametrize(("deployment", "fallback"), with_fallbacks())
class TestCodexResumeFallback:
    def test_keeps_the_thread_while_the_first_deployment_goes_down_and_comes_back(
        self,
        deployment: Deployment,
        pair: DeploymentPair,
        codex: CodexHarness,
        setup: ModelSetup,
        proxy: ProxyClient,
    ) -> None:
        codes: Final = tuple(unique_marker() for _ in range(3))
        workspace: Final = codex.new_workspace(files={"first.txt": _puzzle(codes[0])})
        healthy: Final = _first_in_line(deployment)

        first: Final = codex.exec_with_flags(
            f"{_solve('first.txt')} Reply with that sum and the code.",
            model=setup.model,
            cwd=workspace,
            flags=HIGH_EFFORT,
        )
        assert first.exit_code == 0, first
        assert first.thread_id is not None, first
        assert codes[0] in first.answer, first
        assert first.usage is not None and first.usage.reasoning_output_tokens > 0, first
        served_before: Final = _await_served(proxy, setup, pair.first_id)

        _replace(proxy, pair, healthy.model_copy(update={"api_base": UNREACHABLE}))
        (workspace / "first.txt").unlink()
        _ = (workspace / "second.txt").write_text(_puzzle(codes[1]))
        second: Final = codex.resume(
            first.thread_id,
            f"{_solve('second.txt')} Reply with that sum, the code first.txt held and the code second.txt holds.",
            model=setup.model,
            cwd=workspace,
            flags=HIGH_EFFORT,
        )
        assert second.exit_code == 0, second
        assert all(code in second.answer for code in codes[:2]), second
        assert second.usage is not None and second.usage.reasoning_output_tokens > 0, second
        _ = _await_served(proxy, setup, pair.second_id)

        _replace(proxy, pair, healthy)
        (workspace / "second.txt").unlink()
        _ = (workspace / "third.txt").write_text(_puzzle(codes[2]))
        third: Final = codex.resume(
            first.thread_id,
            f"{_solve('third.txt')} Reply with that sum and the codes first.txt, second.txt and third.txt held.",
            model=setup.model,
            cwd=workspace,
            flags=HIGH_EFFORT,
        )
        assert third.exit_code == 0, third
        assert all(code in third.answer for code in codes), third
        _ = _await_served(proxy, setup, pair.first_id, more_than=served_before)
