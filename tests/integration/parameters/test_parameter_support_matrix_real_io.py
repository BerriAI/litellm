import itertools
from collections.abc import Iterator
from typing import Final

import pytest
from _pytest.mark.structures import ParameterSet
from integration._support.parameter_matrix import Cell, Endpoint, Group, Model, cells, groups, unroutable
from integration._support.parameter_matrix_known_gaps import (
    ANSWERED_BY_LITELLM,
    KNOWN_GAPS,
    KNOWN_PLAIN_FAILURES,
    KNOWN_UNROUTABLE,
    KnownGap,
    KnownPlainFailure,
    candidates,
    covered,
)
from integration._support.parameter_matrix_rig import (
    FIXED_HOST,
    SILENT,
    Rig,
    Unbuildable,
    Unobservable,
    fixed_host,
    gap,
    isolate,
    matrix_rig,
    plain,
    verdict,
)

from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info

_NO_PLAIN_REQUEST: Final = (
    "No plain request for this group reaches the provider, which "
    "test_a_plain_request_for_every_listed_model_reaches_the_provider reports"
)
_LOCAL_MAP: Final = (
    "The matrix is derived from the model cost map in this checkout, run with LITELLM_LOCAL_MODEL_COST_MAP=True "
    "PYTHONPATH=.:tests python -m pytest tests/integration/parameters/test_parameter_support_matrix_real_io.py"
)
_LEDGER: Final = "tests/integration/_support/parameter_matrix_known_gaps.json"
_FIXED: Final = f"is fixed, remove it from {_LEDGER}"
_GONE: Final = (
    f"no longer shows with that drop_params setting. In {_LEDGER}, take the setting off its row, or remove the row "
    "when no setting is left"
)
_UNMATCHED: Final = (
    f"matches no model group LiteLLM lists now, so its model was renamed or removed or its parameter list changed. "
    f"In {_LEDGER}, point the row at a model that still shows the gap, or remove the row"
)
_NARROW: Final = (
    f"no longer shows with that drop_params setting for every model group it covers. In {_LEDGER}, give the "
    "setting its own row whose `models` lists one model of each group that still shows it. It stopped showing for "
    "the groups of"
)


def _listed(endpoint: Endpoint) -> Iterator[ParameterSet]:
    for group in groups(endpoint):
        yield from (pytest.param(group, model, id=f"{endpoint.name.lower()}-{model.key}") for model in group.models)


def _shows(rig: Rig, known: KnownGap, cell: Cell) -> bool | None:
    outcome: Final = verdict(rig, cell)
    if isinstance(outcome, Unobservable | Unbuildable):
        return None
    found: Final = gap(cell, outcome)
    return found is not None and found.kind is known.kind


def _routed(endpoint: Endpoint, key: str) -> Iterator[tuple[Group, Model]]:
    for group in groups(endpoint):
        yield from ((group, model) for model in group.models if model.key == key)


@pytest.fixture(scope="session")
def wires(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    assert get_model_cost_map_source_info()["source"] == "local", _LOCAL_MAP
    with matrix_rig(tmp_path_factory.mktemp("parameter-matrix")) as active:
        yield active


@pytest.fixture
def rig(wires: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:
    isolate(monkeypatch, wires)
    return wires


@pytest.mark.parametrize("cell", [pytest.param(cell, id=cell.id) for cell in cells()])
def test_litellm_sends_drops_or_refuses_a_request_parameter_as_its_supported_list_says(rig: Rig, cell: Cell) -> None:
    outcome: Final = verdict(rig, cell)
    if isinstance(outcome, Unobservable):
        pytest.skip(outcome.reason)
    if isinstance(outcome, Unbuildable):
        pytest.skip(_NO_PLAIN_REQUEST)

    problem: Final = gap(cell, outcome)
    if problem is not None and covered(KNOWN_GAPS, cell, problem.kind):
        pytest.xfail(f"BUG: {problem.problem}")

    assert problem is None or covered(ANSWERED_BY_LITELLM, cell, problem.kind), problem.problem


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params_on", "drop_params_off"])
@pytest.mark.parametrize(
    ("group", "model"), list(itertools.chain.from_iterable(_listed(endpoint) for endpoint in Endpoint))
)
def test_a_plain_request_for_every_listed_model_reaches_the_provider(
    rig: Rig, group: Group, model: Model, drop_params: bool
) -> None:
    sent: Final = plain(rig, group, model, drop_params)
    if sent.strayed and not sent.requests and fixed_host(group, model):
        pytest.skip(FIXED_HOST)

    reason: Final = sent.failure.reason if sent.failure is not None else SILENT
    setting: Final = "on" if drop_params else "off"
    elsewhere: Final = f" after contacting {', '.join(sorted(sent.strayed))}" if sent.strayed else ""
    problem: Final = (
        f"LiteLLM lists {model.key}, but with drop_params {setting} a plain {group.endpoint.value} request for it "
        f"never reaches the api_base it was given for {group.provider}{elsewhere}: {reason}"
    )
    if not sent.requests and KnownPlainFailure(group.endpoint, drop_params, model.key) in KNOWN_PLAIN_FAILURES:
        pytest.xfail(f"BUG: {problem}")

    assert sent.requests, problem


def test_every_listed_chat_and_responses_model_resolves_to_a_provider() -> None:
    lost: Final = frozenset(unroutable())
    new: Final = sorted(lost - KNOWN_UNROUTABLE)
    if lost and not new:
        pytest.xfail(
            f"BUG: LiteLLM lists {len(lost)} models it cannot resolve to a provider: {', '.join(sorted(lost))}"
        )

    assert not new, f"LiteLLM lists {len(new)} models it cannot resolve to a provider: {', '.join(new)}"


@pytest.mark.parametrize(
    "known", [pytest.param(known, id=known.id) for known in sorted(KNOWN_GAPS | ANSWERED_BY_LITELLM, key=str)]
)
def test_every_known_parameter_gap_still_reproduces(rig: Rig, known: KnownGap) -> None:
    seen: Final = tuple((cell.group, _shows(rig, known, cell)) for cell in candidates(known))
    stopped: Final = sorted(group.models[0].key for group, shows in seen if shows is False)

    assert seen, f"The ledger row {known.id} {_UNMATCHED}"
    assert any(shows for _, shows in seen), f"The ledger row {known.id} {_GONE}"
    assert not stopped, f"The ledger row {known.id} {_NARROW} {', '.join(stopped)}"


@pytest.mark.parametrize("known", [pytest.param(known, id=known.id) for known in sorted(KNOWN_PLAIN_FAILURES, key=str)])
def test_every_known_plain_request_failure_still_reproduces(rig: Rig, known: KnownPlainFailure) -> None:
    reached: Final = [
        plain(rig, group, model, known.drop_params).requests for group, model in _routed(known.endpoint, known.model)
    ]

    assert reached and not any(reached), f"The known plain request failure {known.id} {_FIXED}"


def test_every_known_unroutable_model_is_still_unroutable() -> None:
    routed: Final = sorted(KNOWN_UNROUTABLE - frozenset(unroutable()))

    assert not routed, f"These models now resolve to a provider, so each {_FIXED}: {', '.join(routed)}"
