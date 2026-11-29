"""The cost parity suites, their registry rows, their nodeid map and the baseline
tests they mirror must stay one set: a scenario without a row is uncounted, a row
without a scenario is a phantom denominator entry, a nodeid the map does not list
leaves a status result unjoinable, and a source that no longer names a baseline
test, or names one that drives another model, claims parity it does not have."""

from __future__ import annotations

import ast
import base64
import binascii
import json
import struct
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from itertools import chain, product
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import pytest
from _pytest.mark.structures import ParameterSet
from coverage_registry.cost_parity_artifacts import SCENARIOS
from coverage_registry.registry import load_registry
from coverage_registry.schema import LlmCell
from e2e_http import (
    NoBody,
    AbandonedRequest,
    AuthHeaders,
    BinaryStream,
    ProbeResult,
    Result,
    StreamHead,
    StreamingResponse,
    Success,
    UnknownApiError,
)
from llm_translation.cost_oracle import BilledUsage, InconsistentUsage, MissingUsage, Rates, unit_usage
from llm_translation.cost_parity import (
    CHECKS,
    CUSTOM_GROUNDING_RATE,
    CUSTOM_INPUT_RATE,
    CUSTOM_OUTPUT_RATE,
    CUSTOM_UNIT_RATE,
    PRICINGS,
    Attribution,
    Check,
    Clients,
    Deployment,
    Driver,
    Interrupted,
    Leg,
    Observation,
    Pricing,
    Rejected,
    Scenario,
    Sent,
    Turn,
    UnitRate,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
    caller_issued,
    chat_billed_usage,
    custom_rates,
    observe,
    scenario_params,
    turn_rows,
    until_cache_read,
)
from e2e_metadata import Provider
from llm_translation.cost_parity_backends import BEDROCK_HAIKU, GEMINI_FLASH
from llm_translation.test_cost_parity_messages_e2e import FrameDelta, FrameMessage, FrameUsage, StreamFrame, usage_trace
from llm_translation.realtime.realtime_client import ResponseDone, ResponsePayload
from llm_translation.test_cost_parity_native_e2e import converse_stream_usage, invoke_stream_usage
from llm_translation.test_cost_parity_realtime_e2e import realtime_usage_trace
from llm_translation.test_cost_parity_responses_e2e import StoredResponses, stored_then_deleted
from botocore.eventstream import ChecksumMismatch
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from models import (
    CostMap,
    CostMapEntry,
    KeyGenerateBody,
    KeyGenerateResponse,
    KeyInfo,
    KeyInfoResponse,
    LiteLLMParamsBody,
    ModelNewBody,
    ModelNewResponse,
    PromptTokensDetails,
    SpendLogMetadata,
    SpendLogRow,
    SpendLogs,
    TeamNewResponse,
    UserDeleteResponse,
    UserNewBody,
    UserNewResponse,
    Usage,
)
from proxy_client import ProxyClient
from pydantic import BaseModel
from quota_management.spend_tracking.spend_e2e_client import (
    DailyActivityBreakdown,
    DailyActivityKeyBreakdown,
    DailyActivityKeyMetadata,
    DailyActivityKeyMetrics,
    DailyActivityResponse,
    DailyActivityRow,
    SpendClient,
    TeamInfoSpend,
    TeamInfoSpendResponse,
    UserInfoSpend,
    UserInfoSpendResponse,
)

E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
CELLS: Final[tuple[tuple[Scenario, Check], ...]] = tuple(product(SCENARIOS, CHECKS))


CellView = tuple[tuple[str, ...], str, str, str, str, str, str | None, str | None]


def _cost_rows() -> dict[str, LlmCell]:
    return {
        cell.id: cell
        for cell in load_registry()
        if isinstance(cell, LlmCell) and frozenset(cell.assertions) <= frozenset(CHECKS)
    }


def _row_view(cell: LlmCell) -> CellView:
    return (
        cell.assertions,
        cell.subject_endpoint,
        cell.route,
        cell.capability,
        cell.streaming,
        cell.source,
        cell.cost_check,
        cell.pricing,
    )


def _scenario_view(scenario: Scenario, check: Check) -> CellView:
    return (
        (check,),
        scenario.endpoint,
        scenario.deployment.route,
        scenario.capability,
        scenario.streaming,
        "; ".join(scenario.sources),
        check,
        scenario.pricing,
    )


def test_registry_holds_exactly_the_cells_the_suites_parametrize() -> None:
    parametrized: Final = sorted(scenario.cell_id(check) for scenario, check in CELLS)

    assert len(parametrized) == len(frozenset(parametrized)), "two scenarios claim the same registry cell"
    assert sorted(_cost_rows()) == parametrized


def test_each_registry_row_describes_its_scenario_and_check() -> None:
    rows: Final = _cost_rows()

    wrong: Final = {
        scenario.cell_id(check): (_row_view(rows[scenario.cell_id(check)]), _scenario_view(scenario, check))
        for scenario, check in CELLS
        if _row_view(rows[scenario.cell_id(check)]) != _scenario_view(scenario, check)
    }

    assert not wrong, f"registry rows (stored, scenario) that disagree: {wrong}"


def _methods(cls: ast.ClassDef) -> Iterator[str]:
    return (f"{cls.name}::{node.name}" for node in cls.body if isinstance(node, ast.FunctionDef))


def _defined_tests(path: Path) -> frozenset[str]:
    tree: Final = ast.parse(path.read_text())
    functions: Final = (node.name for node in tree.body if isinstance(node, ast.FunctionDef))
    classes: Final = (node for node in tree.body if isinstance(node, ast.ClassDef))
    return frozenset(chain(functions, chain.from_iterable(_methods(cls) for cls in classes)))


def _names_a_defined_test(source: str) -> bool:
    path, _, test = source.partition("::")
    return test.split("[", 1)[0] in _defined_tests(E2E_DIR / path)


def test_every_source_names_a_baseline_test_that_exists() -> None:
    sources: Final = frozenset(chain.from_iterable(scenario.sources for scenario in SCENARIOS))

    missing: Final = sorted(source for source in sources if not _names_a_defined_test(source))

    assert not missing, f"scenario sources that name no test in their baseline file: {missing}"


def _shape(scenario: Scenario) -> tuple[str, str, str, str, str]:
    return (scenario.endpoint, scenario.deployment.route, scenario.capability, scenario.streaming, scenario.variant)


def _pricings_for(scenario: Scenario) -> tuple[str, ...]:
    """A gateway-config deployment keeps the config's pricing, so only its default rates
    are a scenario. Every other deployment runs at both."""
    return ("default",) if scenario.deployment.preconfigured_name else PRICINGS


def test_every_registered_scenario_runs_at_default_and_custom_rates() -> None:
    expected: Final = frozenset(
        chain.from_iterable(product((_shape(scenario),), _pricings_for(scenario)) for scenario in SCENARIOS)
    )

    priced: Final = frozenset((_shape(scenario), scenario.pricing) for scenario in SCENARIOS)

    assert priced == expected


def _module_strings(tree: ast.Module) -> dict[str, str]:
    assigned: Final = (
        (node.targets[0] if isinstance(node, ast.Assign) else node.target, node.value)
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
    )
    return {
        target.id: value.value
        for target, value in assigned
        if isinstance(target, ast.Name) and isinstance(value, ast.Constant) and isinstance(value.value, str)
    }


def _strings_from(path: Path, names: frozenset[str]) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {name: value for name, value in _module_strings(ast.parse(path.read_text())).items() if name in names}


def _values_from(path: Path, names: frozenset[str]) -> dict[str, ast.expr]:
    if not path.is_file():
        return {}
    return {name: value for name, value in _assigned(ast.parse(path.read_text()).body).items() if name in names}


def _imported_values(tree: ast.Module, folder: Path) -> dict[str, ast.expr]:
    """Module-level values (provider tables, param tuples) a baseline imports by name
    from a sibling helper module, so the walk can follow them like local ones."""
    imports: Final = tuple(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module)
    found: Final = (
        _values_from(
            folder / f"{(node.module or '').rsplit('.', 1)[-1]}.py", frozenset(alias.name for alias in node.names)
        )
        for node in imports
    )
    return dict(chain.from_iterable(values.items() for values in found))


def _imported_strings(tree: ast.Module, folder: Path) -> dict[str, str]:
    """String constants a baseline file imports by name from a sibling helper module."""
    imports: Final = tuple(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module)
    found: Final = (
        _strings_from(
            folder / f"{(node.module or '').rsplit('.', 1)[-1]}.py", frozenset(alias.name for alias in node.names)
        )
        for node in imports
    )
    return dict(chain.from_iterable(strings.items() for strings in found))


def _assigned(body: list[ast.stmt]) -> dict[str, ast.expr]:
    pairs: Final = (
        (node.targets[0] if isinstance(node, ast.Assign) else node.target, node.value)
        for node in body
        if isinstance(node, ast.Assign | ast.AnnAssign)
    )
    return {target.id: value for target, value in pairs if isinstance(target, ast.Name) and value is not None}


def _part(part: ast.expr, strings: Mapping[str, str]) -> str | None:
    if isinstance(part, ast.Constant) and isinstance(part.value, str):
        return part.value
    if isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name):
        return strings.get(part.value.id)
    return None


def _rendered(node: ast.JoinedStr, strings: Mapping[str, str]) -> str | None:
    parts: Final = tuple(_part(part, strings) for part in node.values)
    return None if None in parts else "".join(part for part in parts if part is not None)


@dataclass(frozen=True, slots=True)
class _Scope:
    strings: Mapping[str, str]
    values: Mapping[str, ast.expr]
    helpers: Mapping[str, ast.FunctionDef]


def _referenced_strings(path: Path, test: str) -> frozenset[str]:
    """String literals, f-strings over known constants, and module or class constants
    the baseline test reaches through its body and decorators, the module-level
    values it names (param tuples) and the module-level helpers it calls."""
    tree: Final = ast.parse(path.read_text())
    owner, _, method = test.partition("::")
    container: Final = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == owner
    )
    start: Final = (
        next(node for node in ast.walk(container) if isinstance(node, ast.FunctionDef) and node.name == method)
        if method
        else container
    )
    class_body: Final = container.body if method else []
    scope: Final = _Scope(
        strings={
            **_imported_strings(tree, path.parent),
            **_module_strings(tree),
            **_module_strings(ast.Module(body=class_body, type_ignores=[])),
        },
        values={**_imported_values(tree, path.parent), **_assigned(tree.body), **_assigned(class_body)},
        helpers={node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)},
    )
    return frozenset(_reach(start, scope, frozenset()))


def _reach(node: ast.AST, scope: _Scope, seen: frozenset[str]) -> Iterator[str]:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            yield child.value
        if isinstance(child, ast.JoinedStr) and (text := _rendered(child, scope.strings)) is not None:
            yield text
        if isinstance(child, ast.Name) and child.id in scope.strings:
            yield scope.strings[child.id]
        if isinstance(child, ast.Name) and child.id not in seen and child.id in scope.values:
            yield from _reach(scope.values[child.id], scope, seen | {child.id})
        if isinstance(child, ast.Name) and child.id not in seen and child.id in scope.helpers:
            yield from _reach(scope.helpers[child.id], scope, seen | {child.id})


def _drives_the_scenario_model(scenario: Scenario, source: str) -> bool:
    path, _, test = source.partition("::")
    name, _, param = test.partition("[")
    identity: Final = scenario.deployment.preconfigured_name or scenario.deployment.backend
    return identity in param or identity in _referenced_strings(E2E_DIR / path, name)


def test_every_source_drives_the_model_its_scenario_registers() -> None:
    pairs: Final = tuple(
        chain.from_iterable(((scenario, source) for source in scenario.sources) for scenario in SCENARIOS)
    )

    wrong: Final = sorted(
        (scenario.id, source) for scenario, source in pairs if not _drives_the_scenario_model(scenario, source)
    )

    assert not wrong, f"scenarios whose baseline source drives a different model: {wrong}"


def _never_driven(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    return pytest.fail("the checks judge recorded turns and must not drive the scenario again")


RATES: Final = Rates(input=1e-6, output=4e-6)
USAGE: Final = BilledUsage(input_tokens=100, output_tokens=20)
TOTAL: Final = 100 * 1e-6 + 20 * 4e-6
TURN: Final = Turn(request_id="chatcmpl-1", call_id="call-1", usage=USAGE, header_cost=TOTAL)
REFUSED: Final = Rejected(call_id="call-2", status_code=400)
AUDIT: Final = "call-audit"
WHO: Final = Attribution(
    key="sk-scenario", token="hashed-scenario", team_id="team-a", user_id="user-a", model="cost-model", model_id="dep-a"
)


def _observation(
    *turns: Sent, scenario: Scenario | None = None, legs: tuple[Leg, ...] = (), who: Attribution = WHO
) -> Observation:
    return Observation(
        scenario=scenario
        or Scenario(
            endpoint="chat_completions",
            deployment=GEMINI_FLASH,
            capability="basic",
            streaming="nonstream",
            pricing="custom",
            sources=(),
            drive=_never_driven,
        ),
        attribution=who,
        rates=RATES,
        started=datetime(2026, 1, 1, tzinfo=timezone.utc),
        turns=turns or (TURN,),
        legs=legs,
    )


def _row(request_id: str, spend: float, call_id: str = "call-1", **fields: str | None) -> SpendLogRow:
    return SpendLogRow.model_validate(
        {
            "request_id": request_id,
            "api_key": WHO.token,
            "spend": spend,
            "status": "success",
            "model_id": WHO.model_id,
            "model_group": WHO.model,
            "team_id": WHO.team_id,
            "user": WHO.user_id,
            "custom_llm_provider": GEMINI_FLASH.custom_llm_provider,
            "prompt_tokens": USAGE.input_tokens,
            "completion_tokens": USAGE.output_tokens,
            "metadata": SpendLogMetadata(litellm_call_id=call_id).model_dump(),
            **fields,
        }
    )


TURN_ROW: Final = _row(TURN.request_id, TOTAL)
REFUSED_ROW: Final = _row(REFUSED.request_id, 0.0, status="failure")
AUDIT_ROW: Final = _row(AUDIT, 0.0)
AUDITED: Final = Turn(
    request_id=TURN.request_id, call_id=TURN.call_id, usage=USAGE, header_cost=TOTAL, audit_call_ids=(AUDIT,)
)


@dataclass(frozen=True, slots=True)
class CannedProxy:
    """A transport answering each GET with a canned body per path, serialized and parsed
    back the way the proxy's JSON would be, so the checks run on the real clients.
    `writes` answers each POST path from its request body, None for a failed call,
    and `sent` records every POST in order."""

    bodies: Mapping[str, BaseModel]
    writes: Mapping[str, Callable[[BaseModel], BaseModel | None]] = MappingProxyType({})
    sent: list[tuple[str, BaseModel]] = field(default_factory=list)  # mutable-ok: the fake's record of the writes

    def get[R: BaseModel](
        self, path: str, *, headers: BaseModel, params: BaseModel, response_type: type[R], timeout: float | None = None
    ) -> Result[R]:
        return Success[R](status_code=200, data=response_type.model_validate_json(self.bodies[path].model_dump_json()))

    def bearer(self, key: str) -> AuthHeaders:
        return AuthHeaders(authorization=f"Bearer {key}")

    @property
    def master(self) -> AuthHeaders:
        return AuthHeaders(authorization="Bearer sk-master")

    def post[R: BaseModel](
        self, path: str, *, headers: BaseModel, json: BaseModel, response_type: type[R], timeout: float | None = None
    ) -> Result[R]:
        answer: Final = self.writes.get(path)
        if answer is None:
            return pytest.fail(f"the checks only read, yet sent POST {path}")
        self.sent.append((path, json))
        reply: Final = answer(json)
        if reply is None:
            return UnknownApiError(status_code=500, body=f"{path} failed")
        return Success[R](status_code=200, data=response_type.model_validate_json(reply.model_dump_json()))

    def stream(self, path: str, *, headers: BaseModel, json: BaseModel) -> StreamingResponse:
        return pytest.fail(f"the checks only read, yet streamed {path}")

    def open_stream(self, path: str, *, headers: BaseModel, json: BaseModel) -> StreamHead:
        return pytest.fail(f"the checks only read, yet streamed {path}")

    def stream_binary(self, path: str, *, headers: BaseModel, json: BaseModel, chunk_size: int = 8192) -> BinaryStream:
        return pytest.fail(f"the checks only read, yet streamed {path}")

    def send(
        self,
        path: str,
        *,
        headers: BaseModel,
        json: BaseModel,
        params: BaseModel | None = None,
        stream: bool = False,
    ) -> StreamingResponse:
        return pytest.fail(f"the checks only read, yet sent {path}")

    def abandon(
        self, path: str, *, headers: BaseModel, json: BaseModel, after: float
    ) -> AbandonedRequest | StreamingResponse:
        return pytest.fail(f"the checks only read, yet sent {path}")

    def delete[R: BaseModel](
        self,
        path: str,
        *,
        headers: BaseModel,
        json: BaseModel,
        response_type: type[R],
        params: BaseModel | None = None,
    ) -> Result[R]:
        return pytest.fail(f"the checks only read, yet sent DELETE {path}")

    def patch[R: BaseModel](
        self, path: str, *, headers: BaseModel, json: BaseModel, response_type: type[R]
    ) -> Result[R]:
        return pytest.fail(f"the checks only read, yet sent PATCH {path}")

    def put[R: BaseModel](self, path: str, *, headers: BaseModel, json: BaseModel, response_type: type[R]) -> Result[R]:
        return pytest.fail(f"the checks only read, yet sent PUT {path}")

    def probe(self, path: str, *, params: BaseModel, headers: BaseModel | None = None) -> ProbeResult:
        return pytest.fail(f"the checks only read, yet probed {path}")

    def upload[R: BaseModel](
        self,
        path: str,
        *,
        headers: BaseModel,
        form: BaseModel,
        filename: str,
        content: bytes,
        file_content_type: str = "application/jsonl",
        file_field: str = "file",
        params: BaseModel | None = None,
        response_type: type[R],
        timeout: float | None = None,
    ) -> Result[R]:
        return pytest.fail(f"the checks only read, yet uploaded to {path}")

    def download(self, path: str, *, headers: BaseModel) -> StreamingResponse:
        return pytest.fail(f"the checks only read, yet downloaded {path}")


SETTLED: Final = 30.0


def _proxy(
    key_rows: tuple[SpendLogRow, ...],
    *,
    rollups: tuple[float, float, float] | None = None,
    export: tuple[int, float] | None = None,
    poll_timeout: float = SETTLED,
) -> ProxyClient:
    """`poll_timeout` only bounds reads that are already settled, so a read that never
    agrees is a read the test sets a zero budget for (await_converged reads once)."""
    total: Final = sum(row.spend or 0.0 for row in key_rows)
    key, team, user = rollups or (total, total, total)
    requests, exported = export or (len(key_rows), total)
    export_row: Final = DailyActivityKeyBreakdown(
        metrics=DailyActivityKeyMetrics(api_requests=requests, spend=exported), metadata=DailyActivityKeyMetadata()
    )
    bodies: Final[Mapping[str, BaseModel]] = {
        "/spend/logs": SpendLogs(list(key_rows)),
        "/key/info": KeyInfoResponse(info=KeyInfo(spend=key)),
        "/team/info": TeamInfoSpendResponse(team_info=TeamInfoSpend(spend=team)),
        "/user/info": UserInfoSpendResponse(user_info=UserInfoSpend(spend=user)),
        "/user/daily/activity/aggregated": DailyActivityResponse(
            results=[
                DailyActivityRow(date="2026-01-01", breakdown=DailyActivityBreakdown(api_keys={WHO.token: export_row}))
            ]
        ),
    }
    return ProxyClient(
        transport=CannedProxy(bodies), replicas={}, control_replicas={}, poll_timeout=poll_timeout, poll_interval=0.0
    )


def test_a_row_billed_at_the_independent_price_passes_calculation() -> None:
    assert_turns_billed_at_rates(_observation(TURN, REFUSED), ((TURN_ROW,), (REFUSED_ROW,)))


@pytest.mark.parametrize(
    ("observation", "rows", "failure"),
    [
        pytest.param(_observation(), ((_row(TURN.request_id, TOTAL * 1.01),),), "independent price", id="overbilled"),
        pytest.param(
            _observation(
                Turn(request_id=TURN.request_id, call_id=TURN.call_id, usage=MissingUsage("usage"), header_cost=0.0)
            ),
            ((TURN_ROW,),),
            "cannot be billed",
            id="usage_missing",
        ),
        pytest.param(
            _observation(Turn(request_id=TURN.request_id, call_id=TURN.call_id, usage=USAGE, header_cost=0.0)),
            ((TURN_ROW,),),
            "x-litellm-response-cost",
            id="header_disagrees",
        ),
        pytest.param(_observation(), ((TURN_ROW, TURN_ROW),), "exactly one spend row", id="row_duplicated"),
        pytest.param(
            _observation(REFUSED),
            ((_row(REFUSED.request_id, 1e-5, status="failure"),),),
            "refused",
            id="refusal_billed",
        ),
    ],
)
def test_calculation_fails_on_a_wrong_or_unjudgeable_bill(
    observation: Observation, rows: tuple[tuple[SpendLogRow, ...], ...], failure: str
) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_turns_billed_at_rates(observation, rows)


def test_a_turn_row_and_a_free_follow_up_row_pass_attribution() -> None:
    assert_turns_attributed(_proxy((TURN_ROW, AUDIT_ROW)), _observation(AUDITED), ((TURN_ROW,),))


@pytest.mark.parametrize(
    ("turn_row", "key_rows", "failure"),
    [
        pytest.param(_row(TURN.request_id, TOTAL, team_id="team-b"), (), "team_id", id="other_team"),
        pytest.param(_row(TURN.request_id, TOTAL, user="user-b"), (), "'user'", id="other_user"),
        pytest.param(_row(TURN.request_id, TOTAL, model_id="dep-b"), (), "model_id", id="other_deployment"),
        pytest.param(TURN_ROW, (_row("chatcmpl-stray", 0.0),), "neither its turns", id="unexplained_row"),
        pytest.param(TURN_ROW, (_row(AUDIT, 1e-5),), "bill 0", id="billed_follow_up"),
        pytest.param(TURN_ROW, (AUDIT_ROW, AUDIT_ROW), "more than one row", id="repeated_follow_up"),
        pytest.param(TURN_ROW, (TURN_ROW,), "other than one row", id="turn_logged_twice"),
    ],
)
def test_attribution_fails_on_a_row_the_scenario_does_not_own(
    turn_row: SpendLogRow, key_rows: tuple[SpendLogRow, ...], failure: str
) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_turns_attributed(_proxy((turn_row, *key_rows)), _observation(AUDITED), ((turn_row,),))


def test_an_unrouted_call_must_name_no_deployment() -> None:
    scenario: Final = Scenario(
        endpoint="bedrock_native",
        deployment=GEMINI_FLASH,
        capability="basic",
        streaming="nonstream",
        pricing="default",
        sources=(),
        drive=_never_driven,
        row_deployment="none",
        model_group_in_row=False,
        call_id_in_metadata=False,
    )
    unrouted: Final = _row(REFUSED.request_id, 0.0, status="failure", model_id=None)

    assert_turns_attributed(_proxy((unrouted,)), _observation(REFUSED, scenario=scenario), ((unrouted,),))
    with pytest.raises(AssertionError, match="model_id"):
        assert_turns_attributed(_proxy((REFUSED_ROW,)), _observation(REFUSED, scenario=scenario), ((REFUSED_ROW,),))


def test_rollups_that_count_every_row_on_the_key_reconcile() -> None:
    proxy: Final = _proxy((TURN_ROW, AUDIT_ROW, REFUSED_ROW))

    assert_rollups_reconcile(SpendClient(proxy), _observation(AUDITED, REFUSED), ((TURN_ROW,), (REFUSED_ROW,)))


def test_a_zero_spend_scenario_reconciles_against_counters_that_stayed_at_zero() -> None:
    assert_rollups_reconcile(SpendClient(_proxy((REFUSED_ROW,))), _observation(REFUSED), ((REFUSED_ROW,),))


@pytest.mark.parametrize(
    ("proxy", "failure"),
    [
        pytest.param(
            _proxy((TURN_ROW, AUDIT_ROW), export=(1, TOTAL), poll_timeout=0.0),
            "counts 1 requests for the 2 caller-issued",
            id="export_skips_a_row",
        ),
        pytest.param(_proxy((TURN_ROW,), export=(1, TOTAL * 2)), "aggregated spend", id="export_spend_drifts"),
        pytest.param(
            _proxy((TURN_ROW,), rollups=(TOTAL, TOTAL * 2, TOTAL)),
            "/team/info",
            id="team_spend_drifts",
        ),
        pytest.param(
            _proxy((TURN_ROW,), rollups=(TOTAL, TOTAL, TOTAL * 2)),
            "/user/info",
            id="user_spend_drifts",
        ),
        pytest.param(
            _proxy((TURN_ROW,), rollups=(TOTAL * 2, TOTAL, TOTAL)),
            "/key/info",
            id="key_spend_drifts",
        ),
    ],
)
def test_reconciliation_fails_when_a_surface_disagrees_with_the_rows(proxy: ProxyClient, failure: str) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_rollups_reconcile(SpendClient(proxy), _observation(), ((TURN_ROW,),))


def test_a_zero_spend_scenario_fails_reconciliation_when_a_counter_moved() -> None:
    proxy: Final = _proxy((REFUSED_ROW,), rollups=(1e-5, 0.0, 0.0))

    with pytest.raises(AssertionError, match="/key/info"):
        assert_rollups_reconcile(SpendClient(proxy), _observation(REFUSED), ((REFUSED_ROW,),))


@dataclass(frozen=True, slots=True)
class FakeStoredResponses:
    """Stands in for the provider's stored responses: `fail_at` names the call that
    raises, and `deleted` records what the lifecycle cleaned up."""

    fail_at: Literal["create_before_id", "create_after_id", "retrieve", "none"] = "none"
    still_there_after_delete: bool = False
    deleted: list[str] = field(default_factory=list)  # mutable-ok: the fake's record of the deletes it received
    retrieved: list[str] = field(default_factory=list)  # mutable-ok: the fake's record of the ids it was asked for

    def create(self, record: Callable[[str], None]) -> Turn:
        if self.fail_at == "create_before_id":
            raise ConnectionError("the create never answered")
        record("resp_stored")
        if self.fail_at == "create_after_id":
            raise AssertionError("the create answered without x-litellm-call-id")
        return Turn(request_id="call-create", call_id="call-create", usage=USAGE, header_cost=None)

    def retrieve(self, response_id: str) -> tuple[str, str | None]:
        self.retrieved.append(response_id)
        if self.fail_at == "retrieve":
            raise ConnectionError(f"retrieving {response_id} failed")
        return "completed", "call-retrieve"

    def delete(self, response_id: str) -> str | None:
        self.deleted.append(response_id)
        return "call-delete"

    def retrieve_missing(self, response_id: str) -> tuple[int, str | None]:
        self.retrieved.append(response_id)
        return (200, None) if self.still_there_after_delete else (404, "call-gone")

    def calls(self) -> StoredResponses:
        return StoredResponses(
            create=self.create, retrieve=self.retrieve, delete=self.delete, retrieve_missing=self.retrieve_missing
        )


def test_a_stored_response_lifecycle_deletes_what_it_created_and_reports_each_follow_up_call() -> None:
    provider: Final = FakeStoredResponses()

    turn: Final = stored_then_deleted(provider.calls())

    assert provider.deleted == ["resp_stored"]
    assert turn.audit_call_ids == ("call-retrieve", "call-delete", "call-gone")


def test_a_stored_response_is_billed_by_its_call_id_and_read_back_by_the_id_the_client_holds() -> None:
    provider: Final = FakeStoredResponses()

    turn: Final = stored_then_deleted(provider.calls())

    assert (turn.request_id, turn.call_id) == ("call-create", "call-create")
    assert provider.retrieved == ["resp_stored", "resp_stored"]
    assert provider.deleted == ["resp_stored"]


@pytest.mark.parametrize(
    ("fail_at", "error"),
    [
        pytest.param("create_after_id", AssertionError, id="create_check_fails"),
        pytest.param("retrieve", ConnectionError, id="retrieve_fails"),
    ],
)
def test_a_stored_response_is_deleted_when_the_scenario_fails_after_its_create(
    fail_at: Literal["create_after_id", "retrieve"], error: type[Exception]
) -> None:
    provider: Final = FakeStoredResponses(fail_at=fail_at)

    with pytest.raises(error):
        stored_then_deleted(provider.calls())

    assert provider.deleted == ["resp_stored"]


def test_nothing_is_deleted_when_the_create_never_returned_an_id() -> None:
    provider: Final = FakeStoredResponses(fail_at="create_before_id")

    with pytest.raises(ConnectionError):
        stored_then_deleted(provider.calls())

    assert provider.deleted == []


def test_a_stored_response_still_retrievable_after_its_delete_fails_the_scenario() -> None:
    provider: Final = FakeStoredResponses(still_there_after_delete=True)

    with pytest.raises(AssertionError, match="expected a 4xx"):
        stored_then_deleted(provider.calls())

    assert provider.deleted == ["resp_stored"]


CUT: Final = Interrupted(call_id="call-cut", usage=USAGE)
CUT_ROW: Final = _row(CUT.request_id, TOTAL, status="failure")


def test_a_stream_cut_after_content_bills_its_delivered_usage_on_one_failure_row() -> None:
    observation: Final = _observation(CUT)

    assert_turns_billed_at_rates(observation, ((CUT_ROW,),))
    assert_turns_attributed(_proxy((CUT_ROW,)), observation, ((CUT_ROW,),))


def test_a_cut_stream_whose_failure_row_bills_nothing_fails_calculation() -> None:
    with pytest.raises(AssertionError, match="partial usage"):
        assert_turns_billed_at_rates(_observation(CUT), ((_row(CUT.request_id, 0.0, status="failure"),),))


@pytest.mark.parametrize(
    ("row", "failure"),
    [
        pytest.param(_row(CUT.request_id, TOTAL), "status", id="logged_as_success"),
        pytest.param(_row(CUT.request_id, TOTAL, status="failure", user="user-b"), "'user'", id="other_user"),
    ],
)
def test_a_cut_stream_whose_failure_row_is_misfiled_fails_attribution(row: SpendLogRow, failure: str) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_turns_attributed(_proxy((row,)), _observation(CUT), ((row,),))


REPLAY_RATES: Final = Rates(input=2e-6, output=8e-6)
REPLAY_LEG: Final = Leg(deployment=GEMINI_FLASH, model="replay-model", model_id="dep-b", rates=REPLAY_RATES)
REPLAYED_TOTAL: Final = 100 * 2e-6 + 20 * 8e-6
REPLAYED: Final = Turn(request_id="chatcmpl-2", call_id="call-2", usage=USAGE, header_cost=REPLAYED_TOTAL, leg=1)


def _replayed_row(spend: float, **fields: str | None) -> SpendLogRow:
    return _row(
        REPLAYED.request_id,
        spend,
        call_id=REPLAYED.call_id,
        **{"model_id": "dep-b", "model_group": "replay-model", **fields},
    )


def test_each_turn_is_priced_and_attributed_by_the_leg_that_served_it() -> None:
    observation: Final = _observation(TURN, REPLAYED, legs=(REPLAY_LEG,))
    replayed: Final = _replayed_row(REPLAYED_TOTAL)

    assert_turns_billed_at_rates(observation, ((TURN_ROW,), (replayed,)))
    assert_turns_attributed(_proxy((TURN_ROW, replayed)), observation, ((TURN_ROW,), (replayed,)))


def test_a_replayed_turn_priced_at_the_first_legs_rates_fails_calculation() -> None:
    observation: Final = _observation(TURN, REPLAYED, legs=(REPLAY_LEG,))

    with pytest.raises(AssertionError, match="independent price"):
        assert_turns_billed_at_rates(observation, ((TURN_ROW,), (_replayed_row(TOTAL),)))


@pytest.mark.parametrize(
    ("row", "failure"),
    [
        pytest.param(_replayed_row(REPLAYED_TOTAL, model_id="dep-a"), "model_id", id="first_deployment"),
        pytest.param(_replayed_row(REPLAYED_TOTAL, model_group="cost-model"), "model_group", id="first_group"),
    ],
)
def test_a_replayed_turn_filed_under_the_first_leg_fails_attribution(row: SpendLogRow, failure: str) -> None:
    observation: Final = _observation(TURN, REPLAYED, legs=(REPLAY_LEG,))

    with pytest.raises(AssertionError, match=failure):
        assert_turns_attributed(_proxy((TURN_ROW, row)), observation, ((TURN_ROW,), (row,)))


SERVICE_ACCOUNT: Final = Attribution(
    key=WHO.key, token=WHO.token, team_id=WHO.team_id, user_id=None, model=WHO.model, model_id=WHO.model_id
)


def test_a_service_account_key_files_its_rows_and_rollups_under_no_user() -> None:
    teamed: Final = _row(TURN.request_id, TOTAL, user=None)
    observation: Final = _observation(TURN, who=SERVICE_ACCOUNT)

    assert_turns_attributed(_proxy((teamed,)), observation, ((teamed,),))
    assert_rollups_reconcile(SpendClient(_proxy((teamed,), rollups=(TOTAL, TOTAL, 0.0))), observation, ((teamed,),))
    with pytest.raises(AssertionError, match="'user'"):
        assert_turns_attributed(_proxy((TURN_ROW,)), observation, ((TURN_ROW,),))


def _event_header(name: str, value: str) -> bytes:
    encoded: Final = value.encode()
    return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(encoded)) + encoded


def _aws_frame(payload: bytes, *, event_type: str = "", message_type: str = "event") -> bytes:
    """One AWS event stream message: prelude, its CRC32, headers, payload, message CRC32."""
    headers: Final = _event_header(":message-type", message_type) + (
        _event_header(":event-type", event_type) if event_type else _event_header(":exception-type", "throttling")
    )
    prelude: Final = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    head: Final = prelude + struct.pack(">I", binascii.crc32(prelude))
    body: Final = head + headers + payload
    return body + struct.pack(">I", binascii.crc32(body))


def _json_frame(event_type: str, payload: object) -> bytes:
    return _aws_frame(json.dumps(payload).encode(), event_type=event_type)


def _invoke_chunk(event: object) -> bytes:
    return _json_frame("chunk", {"bytes": base64.b64encode(json.dumps(event).encode()).decode()})


CONVERSE_STREAM: Final = b"".join(
    (
        _json_frame("messageStart", {"role": "assistant"}),
        _json_frame("contentBlockDelta", {"delta": {"text": "Hi"}, "contentBlockIndex": 0}),
        _json_frame("messageStop", {"stopReason": "end_turn"}),
        _json_frame("metadata", {"usage": {"inputTokens": 12, "outputTokens": 5, "cacheReadInputTokens": 3}}),
    )
)


def test_converse_stream_usage_is_the_metadata_events_counts() -> None:
    usage: Final = converse_stream_usage(CONVERSE_STREAM)

    assert usage == BilledUsage(input_tokens=15, output_tokens=5, cache_read_tokens=3)


def test_a_converse_stream_without_a_metadata_event_has_no_billable_usage() -> None:
    usage: Final = converse_stream_usage(_json_frame("messageStart", {"role": "assistant"}))

    assert isinstance(usage, MissingUsage)


def test_a_corrupted_event_stream_frame_fails_instead_of_billing_nothing() -> None:
    corrupted: Final = CONVERSE_STREAM[:-1] + bytes([CONVERSE_STREAM[-1] ^ 0xFF])

    with pytest.raises(ChecksumMismatch):
        converse_stream_usage(corrupted)


def test_an_exception_frame_fails_the_turn() -> None:
    with pytest.raises(AssertionError, match="exception frames"):
        converse_stream_usage(CONVERSE_STREAM + _aws_frame(b'{"message":"slow down"}', message_type="exception"))


def test_invoke_stream_usage_reads_input_on_message_start_and_the_last_cumulative_output() -> None:
    stream: Final = b"".join(
        (
            _invoke_chunk(
                {"type": "message_start", "message": {"usage": {"input_tokens": 20, "cache_read_input_tokens": 4}}}
            ),
            _invoke_chunk({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}),
            _invoke_chunk({"type": "message_delta", "usage": {"output_tokens": 2}}),
            _invoke_chunk({"type": "message_delta", "usage": {"output_tokens": 9}}),
        )
    )

    usage: Final = invoke_stream_usage(stream)

    assert usage == BilledUsage(input_tokens=24, output_tokens=9, cache_read_tokens=4)


def test_an_invoke_stream_without_message_start_has_no_billable_usage() -> None:
    usage: Final = invoke_stream_usage(_invoke_chunk({"type": "message_delta", "usage": {"output_tokens": 9}}))

    assert isinstance(usage, MissingUsage)


NATIVE_TURN: Final = Turn(request_id="call-native", call_id="call-native", usage=USAGE, header_cost=TOTAL)
NATIVE_ROW: Final = _row("resp-provider", TOTAL, call_id="call-native")


def test_a_row_filed_under_the_providers_id_is_the_turn_it_carries_the_call_id_of() -> None:
    observation: Final = _observation(NATIVE_TURN)

    assert_turns_attributed(_proxy((NATIVE_ROW,)), observation, ((NATIVE_ROW,),))
    assert_rollups_reconcile(SpendClient(_proxy((NATIVE_ROW,))), observation, ((NATIVE_ROW,),))


@pytest.mark.parametrize(
    ("resolved", "key_rows", "failure"),
    [
        pytest.param(
            (_row("resp-provider", TOTAL, call_id="call-other"),),
            (_row("resp-provider", TOTAL, call_id="call-other"),),
            "litellm_call_id",
            id="another_calls_row",
        ),
        pytest.param((NATIVE_ROW,), (NATIVE_ROW, NATIVE_ROW), "other than one row", id="row_logged_twice"),
        pytest.param((NATIVE_ROW, NATIVE_ROW), (NATIVE_ROW,), "exactly one spend row", id="lookup_resolved_two"),
        pytest.param(
            (NATIVE_ROW,),
            (NATIVE_ROW, _row("resp-provider", 0.0, call_id="call-stray")),
            "neither its turns",
            id="unexplained_row_under_the_same_id",
        ),
    ],
)
def test_a_natively_filed_row_fails_attribution_without_an_exact_call_id_match(
    resolved: tuple[SpendLogRow, ...], key_rows: tuple[SpendLogRow, ...], failure: str
) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_turns_attributed(_proxy(key_rows), _observation(NATIVE_TURN), (resolved,))


def test_a_follow_up_row_filed_under_the_turns_id_counts_as_its_follow_up_call() -> None:
    follow_up: Final = _row("resp-provider", 0.0, call_id="call-retrieve")
    observation: Final = _observation(
        Turn(
            request_id="call-native",
            call_id="call-native",
            usage=USAGE,
            header_cost=TOTAL,
            audit_call_ids=("call-retrieve",),
        )
    )

    assert_turns_attributed(_proxy((NATIVE_ROW, follow_up)), observation, ((NATIVE_ROW,),))


def _legged(*legs: Deployment, legs_on_key: bool = True) -> Scenario:
    return Scenario(
        endpoint="chat_completions",
        deployment=GEMINI_FLASH,
        capability="thinking",
        streaming="nonstream",
        pricing="default",
        sources=(),
        drive=_never_driven,
        legs=legs,
        legs_on_key=legs_on_key,
    )


def test_a_mixed_route_subject_names_every_provider_and_model_its_turns_reach() -> None:
    """Subject holds its providers and models deduped and sorted, whichever leg came first."""
    subject: Final = _legged(BEDROCK_HAIKU).subject()

    assert subject.providers == (Provider.BEDROCK, Provider.GEMINI)
    assert subject.models == (BEDROCK_HAIKU.backend, GEMINI_FLASH.backend)


def test_a_leg_on_the_scenarios_own_route_adds_no_duplicate_provider_or_model() -> None:
    subject: Final = _legged(GEMINI_FLASH).subject()

    assert (subject.providers, subject.models) == ((Provider.GEMINI,), (GEMINI_FLASH.backend,))


def test_a_decoy_kept_off_the_key_is_not_named_in_the_subject() -> None:
    subject: Final = _legged(BEDROCK_HAIKU, legs_on_key=False).subject()

    assert (subject.providers, subject.models) == ((Provider.GEMINI,), (GEMINI_FLASH.backend,))


def test_the_anthropic_to_invoke_replay_is_filed_under_both_providers() -> None:
    replay: Final = next(scenario for scenario in SCENARIOS if scenario.variant == "redacted_anthropic_to_invoke")

    assert replay.subject().providers == (Provider.ANTHROPIC, Provider.BEDROCK)


def _skip_reasons(param: ParameterSet) -> tuple[str, ...]:
    return tuple(str(mark.kwargs.get("reason")) for mark in param.marks if mark.name == "skip")


def _skipped(check: Check) -> tuple[tuple[str, str], ...]:
    return tuple(
        chain.from_iterable(
            ((str(param.id), reason) for reason in _skip_reasons(param)) for param in scenario_params(SCENARIOS, check)
        )
    )


def _deferred_as(marker: str) -> tuple[tuple[str, str, str, str], ...]:
    return tuple(
        sorted(
            (scenario.endpoint, scenario.variant or scenario.capability, scenario.streaming, scenario.pricing)
            for scenario in SCENARIOS
            if marker in (scenario.calculation_deferred_reason or "")
        )
    )


def test_only_the_confirmed_billing_gaps_defer_their_calculation_checks() -> None:
    deferred: Final = tuple(scenario for scenario in SCENARIOS if scenario.calculation_deferred_reason)
    source_skips: Final = frozenset(scenario.id for scenario in SCENARIOS if scenario.skip_reason)

    assert len(deferred) == 8
    assert _deferred_as("code_interpreter_cost_per_session") == tuple(
        sorted(
            ("responses", "container_files", streaming, pricing)
            for streaming, pricing in product(("nonstream", "stream"), ("default", "custom"))
        )
    )
    assert _deferred_as("0 web searches") == (
        ("messages", "tool_search", "nonstream", "default"),
        ("messages", "tool_search", "stream", "default"),
    )
    assert _deferred_as("ignores the deployment's configured custom rates") == (
        ("google_native", "basic", "stream", "custom"),
        ("google_native", "vertex_passthrough", "nonstream", "custom"),
    )
    narrowed: Final = tuple(
        scenario
        for scenario in SCENARIOS
        if scenario.calculation_deferred_reason or scenario.calculation_blocked_reason
    )
    assert tuple(deferral for deferral in _skipped("calculation") if deferral[0] not in source_skips) == tuple(
        (scenario.id, scenario.calculation_deferred_reason or scenario.calculation_blocked_reason or "")
        for scenario in narrowed
    )


def test_only_the_cancelled_background_calculations_are_blocked_on_its_missing_usage() -> None:
    blocked: Final = tuple(scenario for scenario in SCENARIOS if scenario.calculation_blocked_reason)

    assert sorted(scenario.variant for scenario in blocked) == ["background_cancelled"] * 2
    assert all("reports no usage" in (scenario.calculation_blocked_reason or "") for scenario in blocked)


@pytest.mark.parametrize("check", ["attribution", "reconciliation"])
def test_a_deferred_calculation_leaves_its_attribution_and_reconciliation_running(check: Check) -> None:
    deferred: Final = frozenset(
        scenario.id
        for scenario in SCENARIOS
        if scenario.calculation_deferred_reason or scenario.calculation_blocked_reason
    )

    assert deferred
    assert not deferred & frozenset(param_id for param_id, _ in _skipped(check))


def _registered(body: BaseModel) -> BaseModel:
    assert isinstance(body, ModelNewBody), body
    return ModelNewResponse(model_id=f"id-{body.model_name}")


def _user(body: BaseModel) -> BaseModel:
    assert isinstance(body, UserNewBody), body
    return UserNewResponse(user_id=body.user_id or "")


def _key(_: BaseModel) -> BaseModel:
    return KeyGenerateResponse(key="sk-observed", token="hashed-observed")


def _done(_: BaseModel) -> BaseModel:
    return NoBody()


def _users_deleted(_: BaseModel) -> BaseModel:
    return UserDeleteResponse(1)


def _failed(_: BaseModel) -> None:
    return None


def _team(_: BaseModel) -> BaseModel:
    return TeamNewResponse(team_id="team-observed")


LIFECYCLE_WRITES: Final[Mapping[str, Callable[[BaseModel], BaseModel | None]]] = MappingProxyType(
    {
        "/model/new": _registered,
        "/team/new": _team,
        "/user/new": _user,
        "/key/generate": _key,
        "/key/service-account/generate": _key,
        "/key/delete": _done,
        "/user/delete": _users_deleted,
        "/team/delete": _done,
        "/model/delete": _done,
    }
)
GEMINI_ENTRY: Final = CostMapEntry(input_cost_per_token=2e-7, output_cost_per_token=8e-7)
SDK: Final = SdkClients(base_url="http://sdk.invalid", request_timeout=1.0)


@dataclass(frozen=True, slots=True)
class Lifecycle:
    sent: tuple[tuple[str, BaseModel], ...]
    observation: Observation | None
    error: Exception | None

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(path for path, _ in self.sent)

    def bodies(self, path: str) -> tuple[BaseModel, ...]:
        return tuple(body for sent_path, body in self.sent if sent_path == path)


def _answered_turn(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    return (TURN,)


def _driver_that_fails(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    raise ConnectionError("the provider hung up")


def _scenario(
    deployment: Deployment,
    *,
    pricing: Pricing = "custom",
    drive: Driver = _answered_turn,
    legs: tuple[Deployment, ...] = (),
    legs_on_key: bool = True,
    service_account_key: bool = False,
) -> Scenario:
    return Scenario(
        endpoint="chat_completions",
        deployment=deployment,
        capability="basic",
        streaming="nonstream",
        pricing=pricing,
        sources=(),
        drive=drive,
        legs=legs,
        legs_on_key=legs_on_key,
        service_account_key=service_account_key,
    )


def _observe(
    scenario: Scenario,
    *,
    failing: frozenset[str] = frozenset(),
    cost_map: Mapping[str, CostMapEntry] = MappingProxyType({GEMINI_FLASH.cost_map_key: GEMINI_ENTRY}),
) -> Lifecycle:
    """Runs the public observe against the fake proxy, then tears its resources down the
    way the module fixture does, whatever observe raised."""
    fake: Final = CannedProxy(
        bodies={"/public/litellm_model_cost_map": CostMap(dict(cost_map))},
        writes=MappingProxyType(
            {path: _failed if path in failing else answer for path, answer in LIFECYCLE_WRITES.items()}
        ),
    )
    proxy: Final = ProxyClient(transport=fake, replicas={}, control_replicas={}, settle=lambda _written_at: None)
    resources: Final = ResourceManager(client=proxy)
    try:
        observation: Final = observe(Clients(sdk=SDK, proxy=proxy), SpendClient(proxy), resources, scenario)
    except Exception as error:  # noqa: BLE001  # the lifecycle under test records whichever step failed
        resources.teardown()
        return Lifecycle(sent=tuple(fake.sent), observation=None, error=error)
    resources.teardown()
    return Lifecycle(sent=tuple(fake.sent), observation=observation, error=None)


CREATED: Final = ("/model/new", "/team/new", "/user/new", "/key/generate")
TORN_DOWN: Final = ("/key/delete", "/user/delete", "/team/delete", "/model/delete")


def test_observe_creates_a_deployment_team_user_and_key_and_tears_them_down_in_reverse() -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH))

    assert run.error is None and run.observation is not None
    assert run.paths == (*CREATED, *TORN_DOWN)
    who: Final = run.observation.attribution
    (registered,) = run.bodies("/model/new")
    assert isinstance(registered, ModelNewBody)
    assert (who.model, who.model_id, who.team_id, who.key) == (
        registered.model_name,
        f"id-{registered.model_name}",
        "team-observed",
        "sk-observed",
    )
    assert run.observation.turns == (TURN,)


@pytest.mark.parametrize(
    ("failing", "drive", "sent"),
    [
        pytest.param(frozenset[str](), _driver_that_fails, (*CREATED, *TORN_DOWN), id="driver_fails"),
        pytest.param(
            frozenset({"/key/generate"}),
            _answered_turn,
            (*CREATED, "/user/delete", "/team/delete", "/model/delete"),
            id="key_generation_fails",
        ),
        pytest.param(
            frozenset({"/user/new"}),
            _answered_turn,
            ("/model/new", "/team/new", "/user/new", "/team/delete", "/model/delete"),
            id="user_creation_fails",
        ),
        pytest.param(frozenset({"/model/new"}), _answered_turn, ("/model/new",), id="registration_fails"),
    ],
)
def test_every_resource_observe_created_is_deleted_when_a_later_step_fails(
    failing: frozenset[str], drive: Driver, sent: tuple[str, ...]
) -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH, drive=drive), failing=failing)

    assert run.error is not None and run.observation is None
    assert run.paths == sent


def test_a_service_account_scenario_creates_no_user_and_attributes_none() -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH, service_account_key=True))

    assert run.observation is not None and run.observation.attribution.user_id is None
    assert run.paths == (
        "/model/new",
        "/team/new",
        "/key/service-account/generate",
        "/key/delete",
        "/team/delete",
        "/model/delete",
    )


def _key_models(run: Lifecycle) -> list[str]:
    (body,) = run.bodies("/key/generate")
    assert isinstance(body, KeyGenerateBody), body
    return body.models


@pytest.mark.parametrize("legs_on_key", [True, False])
def test_legs_register_before_the_scenario_deployment_and_join_the_key_only_when_on_it(legs_on_key: bool) -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH, legs=(GEMINI_FLASH,), legs_on_key=legs_on_key))

    assert run.observation is not None
    leg, own = run.bodies("/model/new")
    assert isinstance(leg, ModelNewBody) and isinstance(own, ModelNewBody)
    assert run.observation.legs[0].model == leg.model_name
    assert run.observation.attribution.model == own.model_name
    assert _key_models(run) == ([own.model_name, leg.model_name] if legs_on_key else [own.model_name])
    assert run.paths[-2:] == ("/model/delete", "/model/delete")


def _registered_params(run: Lifecycle) -> LiteLLMParamsBody:
    return _registration(run).litellm_params


def test_a_custom_token_scenario_registers_the_rates_it_then_expects() -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH))
    params: Final = _registered_params(run)

    assert run.observation is not None
    assert (params.input_cost_per_token, params.output_cost_per_token) == (CUSTOM_INPUT_RATE, CUSTOM_OUTPUT_RATE)
    assert run.observation.rates == Rates(
        input=CUSTOM_INPUT_RATE,
        output=CUSTOM_OUTPUT_RATE,
        cache_read=params.cache_read_input_token_cost,
        cache_creation=params.cache_creation_input_token_cost,
        reasoning=CUSTOM_OUTPUT_RATE,
    )


def test_a_custom_unit_scenario_registers_its_unit_rate_and_no_token_rates() -> None:
    run: Final = _observe(_scenario(replace(GEMINI_FLASH, unit_rate_field="input_cost_per_query")))
    params: Final = _registered_params(run)

    assert run.observation is not None
    assert (params.input_cost_per_query, params.input_cost_per_token) == (CUSTOM_UNIT_RATE, None)
    assert run.observation.rates == UnitRate(field="input_cost_per_query", rate=CUSTOM_UNIT_RATE)


def test_a_default_scenario_expects_the_cost_map_rates_and_registers_none_of_its_own() -> None:
    run: Final = _observe(_scenario(GEMINI_FLASH, pricing="default"))

    assert run.observation is not None
    assert _registered_params(run).input_cost_per_token is None
    assert run.observation.rates == Rates(input=2e-7, output=8e-7)


@pytest.mark.parametrize(
    ("scenario", "cost_map", "failure"),
    [
        pytest.param(_scenario(GEMINI_FLASH, pricing="default"), {}, "has no entry", id="default_without_an_entry"),
        pytest.param(
            _scenario(replace(GEMINI_FLASH, unit_rate_field="input_cost_per_query"), pricing="default"),
            {GEMINI_FLASH.cost_map_key: GEMINI_ENTRY},
            "declares no input_cost_per_query",
            id="unit_rate_undeclared",
        ),
        pytest.param(
            _scenario(replace(GEMINI_FLASH, code_interpreter_fee_key="azure/container")),
            {"azure/container": CostMapEntry()},
            "declares no code_interpreter_cost_per_session",
            id="session_fee_undeclared",
        ),
        pytest.param(
            _scenario(replace(GEMINI_FLASH, preconfigured_name="gateway-model")),
            {},
            "keeps its config pricing",
            id="custom_pricing_on_a_gateway_deployment",
        ),
    ],
)
def test_a_scenario_whose_rates_are_not_declared_fails_before_registering_anything(
    scenario: Scenario, cost_map: Mapping[str, CostMapEntry], failure: str
) -> None:
    run: Final = _observe(scenario, cost_map=cost_map)

    assert isinstance(run.error, AssertionError) and failure in str(run.error)
    assert "/model/new" not in run.paths


def test_a_gateway_config_deployment_is_called_as_is_with_no_deployment_id_to_check() -> None:
    run: Final = _observe(_scenario(replace(GEMINI_FLASH, preconfigured_name="gateway-model"), pricing="default"))

    assert run.observation is not None
    assert (run.observation.attribution.model, run.observation.attribution.model_id) == ("gateway-model", None)
    assert "/model/new" not in run.paths and _key_models(run) == ["gateway-model"]


SEARCH_RATE: Final = UnitRate(field="input_cost_per_query", rate=0.002)
SEARCHED: Final = Turn(request_id="rerank-1", call_id="call-1", usage=unit_usage(3, "search"), header_cost=0.006)


def _unit_observation(turn: Turn) -> Observation:
    scenario: Final = Scenario(
        endpoint="rerank",
        deployment=GEMINI_FLASH,
        capability="basic",
        streaming="nonstream",
        pricing="custom",
        sources=(),
        drive=_never_driven,
    )
    return replace(_observation(turn, scenario=scenario), rates=SEARCH_RATE)


def test_a_unit_billed_row_passes_at_its_units_times_the_unit_rate() -> None:
    assert_turns_billed_at_rates(_unit_observation(SEARCHED), ((_row(SEARCHED.request_id, 0.006),),))


@pytest.mark.parametrize(
    ("turn", "spend", "failure"),
    [
        pytest.param(SEARCHED, 0.004, "search\\(s\\) x input_cost_per_query", id="row_mispriced"),
        pytest.param(replace(SEARCHED, header_cost=0.004), 0.006, "x-litellm-response-cost", id="header_mispriced"),
        pytest.param(replace(SEARCHED, usage=unit_usage(0, "search")), 0.0, "reports no billed search", id="no_units"),
        pytest.param(replace(SEARCHED, usage=USAGE), 0.006, "against", id="tokens_against_a_unit_rate"),
    ],
)
def test_a_unit_billed_turn_fails_on_a_wrong_price_header_or_unit_count(turn: Turn, spend: float, failure: str) -> None:
    with pytest.raises(AssertionError, match=failure):
        assert_turns_billed_at_rates(_unit_observation(turn), ((_row(turn.request_id, spend),),))


def test_a_streamed_turn_is_held_to_its_row_and_not_to_a_cost_header_it_never_sends() -> None:
    streamed: Final = Scenario(
        endpoint="chat_completions",
        deployment=GEMINI_FLASH,
        capability="basic",
        streaming="stream",
        pricing="custom",
        sources=(),
        drive=_never_driven,
    )

    assert_turns_billed_at_rates(_observation(replace(TURN, header_cost=None), scenario=streamed), ((TURN_ROW,),))


def _cache_reads(*counts: int) -> Callable[[], Turn]:
    turns: Final = iter(
        replace(TURN, request_id=f"chatcmpl-{index}", usage=BilledUsage(100, 20, cache_read_tokens=count))
        for index, count in enumerate(counts)
    )
    return lambda: next(turns)


def test_a_cache_read_on_the_first_send_is_one_turn() -> None:
    assert tuple(turn.request_id for turn in until_cache_read(_cache_reads(40))) == ("chatcmpl-0",)


def test_every_resent_turn_is_kept_until_the_cache_reads() -> None:
    turns: Final = until_cache_read(_cache_reads(0, 0, 40))

    assert tuple(turn.request_id for turn in turns) == ("chatcmpl-0", "chatcmpl-1", "chatcmpl-2")


def test_a_cache_that_never_reads_fails_after_the_last_attempt() -> None:
    with pytest.raises(AssertionError, match="no cache read on the last reading turn"):
        until_cache_read(_cache_reads(0, 0, 0), attempts=3)


@pytest.mark.parametrize(
    ("usage", "read", "written", "grounded"),
    [
        pytest.param(
            Usage(
                prompt_tokens=100,
                completion_tokens=10,
                cache_read_input_tokens=40,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=30),
            ),
            30,
            0,
            0,
            id="details_cache_read_wins",
        ),
        pytest.param(
            Usage(prompt_tokens=100, completion_tokens=10, cache_read_input_tokens=40), 40, 0, 0, id="top_level_read"
        ),
        pytest.param(
            Usage(
                prompt_tokens=100,
                completion_tokens=10,
                cache_creation_input_tokens=20,
                prompt_tokens_details=PromptTokensDetails(cache_write_tokens=5),
            ),
            0,
            20,
            0,
            id="top_level_write_wins",
        ),
        pytest.param(
            Usage(
                prompt_tokens=100,
                completion_tokens=10,
                prompt_tokens_details=PromptTokensDetails(
                    cache_write_tokens=5, web_search_requests=2, google_maps_grounding_requests=1
                ),
            ),
            0,
            5,
            3,
            id="details_write_and_grounding",
        ),
    ],
)
def test_chat_usage_reads_cache_and_grounding_counts_from_either_place_litellm_reports_them(
    usage: Usage, read: int, written: int, grounded: int
) -> None:
    billed: Final = chat_billed_usage(usage)

    assert isinstance(billed, BilledUsage)
    assert (billed.cache_read_tokens, billed.cache_creation_tokens, billed.grounding_requests) == (
        read,
        written,
        grounded,
    )


def test_chat_usage_without_a_usage_block_is_missing_not_zero() -> None:
    assert isinstance(chat_billed_usage(None), MissingUsage)


def test_a_cut_streams_failure_row_reconciles_like_any_billed_row() -> None:
    assert_rollups_reconcile(SpendClient(_proxy((CUT_ROW,))), _observation(CUT), ((CUT_ROW,),))


SESSION_SCENARIO: Final = Scenario(
    endpoint="realtime",
    deployment=GEMINI_FLASH,
    capability="basic",
    streaming="stream",
    pricing="custom",
    sources=(),
    drive=_never_driven,
    session_row=True,
    call_id_in_metadata=False,
    cost_header=False,
)
SESSION_TURN: Final = Turn(request_id="realtime-session", call_id="realtime-session", usage=USAGE, header_cost=None)


def test_a_realtime_session_is_found_as_the_only_row_on_its_key_and_attributed_by_it() -> None:
    session_row: Final = _row("server-generated-call-id", TOTAL)
    observation: Final = _observation(SESSION_TURN, scenario=SESSION_SCENARIO)
    proxy: Final = _proxy((session_row,))

    rows: Final = turn_rows(proxy, observation)

    assert rows == ((session_row,),)
    assert_turns_billed_at_rates(observation, rows)
    assert_turns_attributed(proxy, observation, rows)
    assert_rollups_reconcile(SpendClient(proxy), observation, rows)


def test_a_gateway_config_deployment_row_is_not_held_to_a_deployment_id() -> None:
    gateway: Final = replace(WHO, model_id=None)
    row: Final = _row(TURN.request_id, TOTAL, model_id="whatever-the-gateway-assigned")

    assert_turns_attributed(_proxy((row,)), _observation(TURN, who=gateway), ((row,),))


MAPS_ENTRY: Final = CostMapEntry(
    input_cost_per_token=2e-7,
    output_cost_per_token=8e-7,
    google_maps_grounding_cost_per_query=0.014,
    web_search_billing_unit="per_query",
)
SEARCH_ENTRY: Final = CostMapEntry(
    input_cost_per_token=2e-7,
    output_cost_per_token=8e-7,
    search_context_cost_per_query={"search_context_size_medium": 0.014},
)


def _registration(run: Lifecycle) -> ModelNewBody:
    (body,) = run.bodies("/model/new")
    assert isinstance(body, ModelNewBody), body
    return body


def test_custom_maps_grounding_registers_its_own_rate_with_the_backends_billing_unit() -> None:
    run: Final = _observe(
        _scenario(replace(GEMINI_FLASH, grounding="maps")),
        cost_map=MappingProxyType({GEMINI_FLASH.cost_map_key: MAPS_ENTRY}),
    )
    body: Final = _registration(run)

    assert run.observation is not None
    assert body.litellm_params.google_maps_grounding_cost_per_query == CUSTOM_GROUNDING_RATE
    assert body.model_info.web_search_billing_unit == "per_query"
    assert run.observation.rates == replace(
        custom_rates(), grounding_request=CUSTOM_GROUNDING_RATE, grounding_per_prompt=False
    )


def test_custom_search_grounding_registers_its_own_rate_billed_per_prompt_when_the_backend_names_no_unit() -> None:
    run: Final = _observe(
        _scenario(replace(GEMINI_FLASH, grounding="search")),
        cost_map=MappingProxyType({GEMINI_FLASH.cost_map_key: SEARCH_ENTRY}),
    )
    body: Final = _registration(run)

    assert run.observation is not None
    assert body.litellm_params.search_context_cost_per_query == {"search_context_size_medium": CUSTOM_GROUNDING_RATE}
    assert body.model_info.web_search_billing_unit == "per_prompt"
    assert run.observation.rates == replace(
        custom_rates(), grounding_request=CUSTOM_GROUNDING_RATE, grounding_per_prompt=True
    )


def test_default_grounding_registers_nothing_and_expects_the_cost_map_rate_and_unit() -> None:
    run: Final = _observe(
        _scenario(replace(GEMINI_FLASH, grounding="maps"), pricing="default"),
        cost_map=MappingProxyType({GEMINI_FLASH.cost_map_key: MAPS_ENTRY}),
    )
    body: Final = _registration(run)

    assert run.observation is not None
    assert body.litellm_params.google_maps_grounding_cost_per_query is None
    assert body.model_info.web_search_billing_unit is None
    assert run.observation.rates == Rates(input=2e-7, output=8e-7, grounding_request=0.014, grounding_per_prompt=False)


SETTLEMENT_ROW: Final = TURN_ROW.model_copy(
    update={
        "request_id": "resp_queued_background_cost",
        "spend": 1e-5,
        "metadata": SpendLogMetadata(litellm_call_id="call-poll", internal_call_origin="background_response_cost_poll"),
    }
)
RETRY_ROW: Final = TURN_ROW.model_copy(
    update={
        "request_id": "chatcmpl-retried",
        "spend": 2e-5,
        "metadata": SpendLogMetadata(litellm_call_id="call-retry", billed_retry_attempt=True),
    }
)


def test_the_export_counts_only_caller_rows_while_every_row_counts_toward_spend() -> None:
    rows_on_key: Final = (TURN_ROW, SETTLEMENT_ROW, RETRY_ROW)
    proxy: Final = _proxy(rows_on_key, export=(1, TOTAL + 1e-5 + 2e-5))

    assert_rollups_reconcile(SpendClient(proxy), _observation(), ((TURN_ROW,),))


@pytest.mark.parametrize(
    ("export", "failure"),
    [
        pytest.param((3, TOTAL + 1e-5 + 2e-5), "counts 3 requests for the 1 caller-issued", id="internal_rows_counted"),
        pytest.param((1, TOTAL), "aggregated spend", id="internal_spend_left_out"),
    ],
)
def test_the_export_fails_when_it_counts_internal_rows_or_drops_their_spend(
    export: tuple[int, float], failure: str
) -> None:
    proxy: Final = _proxy((TURN_ROW, SETTLEMENT_ROW, RETRY_ROW), export=export, poll_timeout=0.0)

    with pytest.raises(AssertionError, match=failure):
        assert_rollups_reconcile(SpendClient(proxy), _observation(), ((TURN_ROW,),))


def _settled(*, blocked: str | None) -> Observation:
    scenario: Final = Scenario(
        endpoint="responses",
        deployment=GEMINI_FLASH,
        capability="basic",
        streaming="nonstream",
        pricing="custom",
        sources=(),
        drive=_never_driven,
        call_id_in_metadata=False,
        cost_header=False,
        calculation_blocked_reason=blocked,
    )
    cancelled: Final = Turn(
        request_id=SETTLEMENT_ROW.request_id or "", call_id="", usage=MissingUsage("usage"), header_cost=None
    )
    return _observation(cancelled, scenario=scenario)


def test_a_blocked_turn_without_usage_is_still_attributed_by_identity_and_status() -> None:
    settled: Final = SETTLEMENT_ROW.model_copy(update={"spend": 0.0})

    assert_turns_attributed(_proxy((settled,)), _settled(blocked="blocked: no usage"), ((settled,),))


def test_a_turn_without_usage_fails_attribution_unless_its_calculation_is_blocked() -> None:
    settled: Final = SETTLEMENT_ROW.model_copy(update={"spend": 0.0})

    with pytest.raises(AssertionError, match="cannot be billed"):
        assert_turns_attributed(_proxy((settled,)), _settled(blocked=None), ((settled,),))


@pytest.mark.parametrize(
    ("metadata", "counted"),
    [
        pytest.param(None, True, id="no_metadata"),
        pytest.param(SpendLogMetadata(), True, id="no_marker"),
        pytest.param(SpendLogMetadata(internal_call_origin=""), True, id="empty_origin_is_external"),
        pytest.param(SpendLogMetadata(internal_call_origin="background_response_cost_poll"), False, id="internal"),
        pytest.param(SpendLogMetadata(billed_retry_attempt=False), True, id="not_a_retry"),
        pytest.param(SpendLogMetadata(billed_retry_attempt=True), False, id="billed_retry"),
    ],
)
def test_a_row_counts_as_a_caller_request_exactly_when_the_export_counts_it(
    metadata: SpendLogMetadata | None, counted: bool
) -> None:
    assert caller_issued(TURN_ROW.model_copy(update={"metadata": metadata})) is counted


def test_a_blocked_turn_with_inconsistent_usage_still_fails_attribution() -> None:
    settled: Final = SETTLEMENT_ROW.model_copy(update={"spend": 0.0})
    observation: Final = replace(
        _settled(blocked="blocked: no usage"),
        turns=(
            Turn(
                request_id=SETTLEMENT_ROW.request_id or "",
                call_id="",
                usage=InconsistentUsage("cached tokens above input"),
                header_cost=None,
            ),
        ),
    )

    with pytest.raises(AssertionError, match="cannot be billed"):
        assert_turns_attributed(_proxy((settled,)), observation, ((settled,),))


def test_the_cut_stream_trace_keeps_only_types_usage_counts_and_counting_digits() -> None:
    frames: Final = (
        StreamFrame(type="message_start", message=FrameMessage(usage=FrameUsage(input_tokens=21, output_tokens=1))),
        StreamFrame(type="content_block_start"),
        StreamFrame(type="content_block_delta", delta=FrameDelta(text="1\n2\n")),
        StreamFrame(type="content_block_delta", delta=FrameDelta(text="3 sk-live-secret Authorization: Bearer x\n")),
        StreamFrame(type="message_delta", usage=FrameUsage(output_tokens=7)),
    )

    trace: Final = usage_trace(frames, unparsed=1)

    assert trace == (
        "types=[message_start, content_block_start, content_block_delta*2, message_delta] unparsed=1 "
        "message_start=[in=21 out=1 cache_read=None cache_write=None] "
        "message_delta=[in=None out=7 cache_read=None cache_write=None] "
        "text='1\\n2\\n3    \\n'"
    )


def test_the_cut_stream_trace_caps_the_delivered_text() -> None:
    frames: Final = (StreamFrame(type="content_block_delta", delta=FrameDelta(text="7" * 1000)),)

    assert "7" * 300 + "'" in usage_trace(frames) and "7" * 301 not in usage_trace(frames)


def test_the_realtime_usage_trace_keeps_only_each_response_dones_counts() -> None:
    done: Final = (
        ResponseDone(
            type="response.done",
            response=ResponsePayload(
                usage={
                    "input_tokens": 163,
                    "output_tokens": 25,
                    "input_token_details": {"text_tokens": 140, "audio_tokens": 0, "cached_tokens": 0},
                    "output_tokens_details": {"audio_tokens": 25},
                    "transcript": "sk-live-secret what the user said",
                },
            ),
        ),
        ResponseDone(type="response.done", response=ResponsePayload(usage=None)),
    )

    trace: Final = realtime_usage_trace(done)

    assert trace == (
        "response.done=2 #1 in=163 out=25 "
        "input_token_details=[text=140 audio=0 cached=0 cached_text=None cached_audio=None] "
        "input_tokens_details=[none] output_token_details=[none] output_tokens_details=[text=None audio=25]; "
        "#2 usage=none"
    )
