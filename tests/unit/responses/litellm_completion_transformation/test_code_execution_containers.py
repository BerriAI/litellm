from types import MappingProxyType
from typing import Final

import pytest

from litellm.responses.litellm_completion_transformation.code_execution_containers import (
    container_for_deployment,
    containers_of_code_runs,
)
from litellm.responses.utils import ResponsesAPIRequestUtils

_CODE_TOOLS: Final = [{"type": "code_execution_20250825", "name": "code_execution"}]
_SERVED_BY_A: Final = MappingProxyType({"litellm_metadata": {"model_info": {"id": "claude-a"}}})


def _code_run(container_id: str) -> dict[str, object]:
    return {"type": "code_interpreter_call", "id": f"srvtoolu_{container_id}", "container_id": container_id}


def _issued_by(provider: str, model_id: str | None, container: str) -> dict[str, object]:
    return _code_run(ResponsesAPIRequestUtils.build_container_id(provider, model_id, container))


@pytest.mark.parametrize(
    ("code_runs", "expected"),
    [
        pytest.param(
            (_issued_by("anthropic", "claude-a", "container_old"), _issued_by("anthropic", "claude-a", "container_new")),
            "container_new",
            id="the-newest-container-the-deployment-issued",
        ),
        pytest.param(
            (_issued_by("anthropic", "claude-a", "container_own"), _issued_by("anthropic", "claude-b", "container_b")),
            "container_own",
            id="skips-a-newer-container-another-deployment-issued",
        ),
        pytest.param(
            (_issued_by("azure_ai", "claude-a", "container_foundry"),),
            None,
            id="skips-a-container-another-provider-issued",
        ),
        pytest.param((_code_run("container_raw"),), None, id="skips-a-container-no-deployment-is-named-for"),
    ],
)
def test_a_follow_up_names_only_a_container_the_serving_deployment_issued(
    code_runs: tuple[dict[str, object], ...], expected: str | None
) -> None:
    issued: Final = containers_of_code_runs(code_runs)

    assert container_for_deployment(issued, _CODE_TOOLS, "anthropic", _SERVED_BY_A) == expected
