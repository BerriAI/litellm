import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

from litellm.proxy.auth.requested_model import (
    MAX_LOGGED_ENTRIES,
    MAX_LOGGED_MODEL_LENGTH,
    MAX_LOGGED_MODELS,
    InvalidModel,
    ModelRequest,
    RequestedModels,
    RouterGroups,
    identify,
    logged_models,
)
from litellm.proxy.common_utils.http_parsing_utils import DispatchedUrlModel, ResolvedModelTarget


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _UrlModel(_Frozen):
    name: str
    target: str


class _Request(_Frozen):
    route: str
    body: dict[str, object]
    headers: dict[str, object] | None = None
    query: dict[str, object] | None = None
    handler_model: str | None = None
    url_model: _UrlModel | None = None
    managed_models: tuple[str, ...] = ()
    deployment_groups: dict[str, str] = {}
    is_eu_jev_decision: bool = False
    checks_url_model: bool = True


class _Invalid(_Frozen):
    invalid: str


class _Case(_Frozen):
    name: str
    request: _Request
    expected: tuple[str, ...] | _Invalid


class _LoggedCase(_Frozen):
    name: str
    route: str
    body: dict[str, object]
    expected: tuple[str, ...]


class _Groups(_Frozen):
    names: frozenset[str]
    azure: frozenset[str]
    nvidia_nim: frozenset[str]


class _CaseFile(_Frozen):
    router_groups: _Groups
    cases: tuple[_Case, ...]
    logged_cases: tuple[_LoggedCase, ...]


_FILE: Final = _CaseFile.model_validate_json(Path(__file__).with_name("requested_model_cases.json").read_bytes())
_GROUPS: Final = RouterGroups(
    names=_FILE.router_groups.names, azure=_FILE.router_groups.azure, nvidia_nim=_FILE.router_groups.nvidia_nim
)
_VERTEX_MODELS: Final = "/vertex_ai/v1/projects/p/locations/l/publishers/google/models"


def _identify(request: _Request) -> RequestedModels | InvalidModel:
    url_model: Final = request.url_model
    return identify(
        ModelRequest(
            route=request.route,
            body=request.body,
            headers=request.headers,
            query=request.query,
            handler_model=request.handler_model,
            url_model=None if url_model is None else DispatchedUrlModel(url_model.name, "applied", url_model.target),
            managed_models=request.managed_models,
            deployment_groups=request.deployment_groups,
            groups=_GROUPS,
            is_eu_jev_decision=request.is_eu_jev_decision,
            checks_url_model=request.checks_url_model,
        )
    )


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}: {case.request.route}") for case in _FILE.cases])
def test_a_request_asks_for_the_models_its_case_lists(case: _Case) -> None:
    answer: Final = _identify(case.request)
    if isinstance(case.expected, _Invalid):
        assert isinstance(answer, InvalidModel)
        assert answer.detail.startswith(case.expected.invalid)
    else:
        assert answer == RequestedModels(case.expected)


@pytest.mark.parametrize(
    "route",
    [
        "/gemini/v1beta/models/allowed:countTokens/../secret:generateContent",
        "/gemini/v1beta/models/allowed:countTokens/%2e%2e/secret:generateContent",
        "/gemini/v1beta/models/allowed:countTokens/%252e%252e/secret:generateContent",
        "/gemini/v1beta/models/secret%3AgenerateContent",
        "/gemini/v1beta/models/secret%253AgenerateContent",
        "/gemini/v1beta/%6dodels/secret:generateContent",
        "/azure/openai/deployments/plain/../secret/chat/completions",
        "/azure/openai/deployments/plain/%2e%2e/secret/chat/completions",
        "/azure/openai/deployments/plain/%252e%252e/secret/chat/completions",
        "/azure/openai%2Fdeployments%2Fsecret/chat/completions",
        "/azure_ai/openai/%64eployments/secret/chat/completions",
        f"{_VERTEX_MODELS}/allowed:countTokens/../secret:generateContent",
        f"{_VERTEX_MODELS}/allowed:countTokens/%2e%2e/secret:generateContent",
        f"{_VERTEX_MODELS}/secret%3AgenerateContent",
        "/vertex_ai/v1/projects/p/locations/l/publishers/google/%6dodels/secret:generateContent",
    ],
)
def test_a_path_the_upstream_reads_differently_names_the_model_it_reaches(route: str) -> None:
    answer: Final = _identify(_Request(route=route, body={"model": "allowed"}))
    assert isinstance(answer, RequestedModels)
    assert "secret" in answer.models


def test_a_model_already_resolved_past_its_aliases_stays_marked_beside_the_same_name_in_the_body() -> None:
    answer: Final = identify(
        ModelRequest(
            route="/v1/audio/speech",
            body={"model": "gpt"},
            url_model=DispatchedUrlModel("alias", "applied", ResolvedModelTarget("gpt")),
        )
    )
    assert isinstance(answer, RequestedModels)
    assert [type(model) for model in answer.models] == [ResolvedModelTarget]


def _logged(route: str, body: dict[str, object]) -> tuple[str, ...]:
    return tuple(f"{model.provider}/{model.name}" for model in logged_models(route, body))


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}: {case.route}") for case in _FILE.logged_cases])
def test_a_forwarded_body_names_the_models_its_case_lists(case: _LoggedCase) -> None:
    assert _logged(case.route, case.body) == case.expected


def _batch(*models: str) -> dict[str, object]:
    return {"requests": [{"params": {"model": model}} for model in models]}


def test_a_batch_of_many_models_is_read_only_up_to_the_limits() -> None:
    route: Final = "/anthropic/v1/messages/batches"
    many: Final = _logged(route, _batch(*(f"m{n}" for n in range(MAX_LOGGED_MODELS + 1))))
    assert many == tuple(f"anthropic/m{n}" for n in range(MAX_LOGGED_MODELS))
    assert _logged(route, _batch(*["a"] * (MAX_LOGGED_ENTRIES - 1), "last", "unread")) == (
        "anthropic/a",
        "anthropic/last",
    )
    assert _logged(route, _batch("x" * (MAX_LOGGED_MODEL_LENGTH + 1))) == (
        "anthropic/" + "x" * MAX_LOGGED_MODEL_LENGTH,
    )
