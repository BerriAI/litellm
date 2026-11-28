"""The cost parity suites, their registry rows, their nodeid map and the baseline
tests they mirror must stay one set: a scenario without a row is uncounted, a row
without a scenario is a phantom denominator entry, a nodeid the map does not list
leaves a status result unjoinable, and a source that no longer names a baseline
test, or names one that drives another model, claims parity it does not have."""

from __future__ import annotations

import ast
import contextlib
import io
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain, product
from pathlib import Path
from typing import Final, Literal

import pytest
from coverage_registry.registry import REGISTRY_DIR, load_registry
from coverage_registry.schema import LlmCell
from e2e_http import (
    AbandonedRequest,
    AuthHeaders,
    BinaryStream,
    ProbeResult,
    Result,
    StreamHead,
    StreamingResponse,
    Success,
)
from junit_properties import covers_from_item
from llm_translation import test_cost_parity_chat_completions_e2e as chat_suite
from llm_translation import test_cost_parity_google_e2e as google_suite
from llm_translation import test_cost_parity_messages_e2e as messages_suite
from llm_translation import test_cost_parity_native_e2e as native_suite
from llm_translation import test_cost_parity_realtime_e2e as realtime_suite
from llm_translation import test_cost_parity_responses_e2e as responses_suite
from llm_translation import test_cost_parity_units_e2e as units_suite
from llm_translation.cost_oracle import BilledUsage, MissingUsage, Rates
from llm_translation.cost_parity import (
    CHECKS,
    PRICINGS,
    Attribution,
    Check,
    Clients,
    Observation,
    Rejected,
    Scenario,
    Sent,
    Turn,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
)
from llm_translation.cost_parity_backends import GEMINI_FLASH
from models import KeyInfo, KeyInfoResponse, SpendLogMetadata, SpendLogRow, SpendLogs
from proxy_client import ProxyClient
from pydantic import BaseModel, ConfigDict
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
SCENARIOS: Final[tuple[Scenario, ...]] = (
    *chat_suite.SCENARIOS,
    *google_suite.SCENARIOS,
    *messages_suite.SCENARIOS,
    *native_suite.SCENARIOS,
    *realtime_suite.SCENARIOS,
    *responses_suite.SCENARIOS,
    *units_suite.SCENARIOS,
)
CELLS: Final[tuple[tuple[Scenario, Check], ...]] = tuple(product(SCENARIOS, CHECKS))

NODES_FILE: Final = REGISTRY_DIR / "llm_cost_parity_nodes.json"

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


class NodeCell(BaseModel):
    model_config = ConfigDict(frozen=True)

    nodeid: str
    cell: str


class NodeMap(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1]
    nodes: tuple[NodeCell, ...]


class _CollectedCostNodes:
    """Pytest plugin: every collected node with the registry cells it declares."""

    def __init__(self) -> None:
        self.nodes: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.nodes = tuple((item.nodeid, covers_from_item(item)) for item in session.items)


def _collected(paths: frozenset[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    sink: Final = _CollectedCostNodes()
    with contextlib.redirect_stdout(io.StringIO()):
        exit_code: Final = pytest.main(
            ["--collect-only", "-qq", "-p", "no:cacheprovider", "-p", "no:pytest-retry", *sorted(paths)],
            plugins=[sink],
        )
    assert exit_code == pytest.ExitCode.OK, f"collecting the cost parity suites exited {exit_code}"
    return sink.nodes


def test_nodeid_map_matches_what_pytest_collects() -> None:
    mapped: Final = NodeMap.model_validate_json(NODES_FILE.read_text()).nodes
    files: Final = frozenset(str(E2E_DIR / node.nodeid.split("::", 1)[0]) for node in mapped)

    collected: Final = _collected(files)

    assert all(len(cells) == 1 for _, cells in collected), "every cost parity node must cover exactly one cell"
    assert sorted((nodeid, cells[0]) for nodeid, cells in collected) == sorted(
        (node.nodeid, node.cell) for node in mapped
    )
    assert sorted(node.cell for node in mapped) == sorted(scenario.cell_id(check) for scenario, check in CELLS)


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


def _observation(*turns: Sent, scenario: Scenario | None = None) -> Observation:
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
        attribution=WHO,
        rates=RATES,
        started=datetime(2026, 1, 1, tzinfo=timezone.utc),
        turns=turns or (TURN,),
    )


def _row(request_id: str, spend: float, **fields: str | None) -> SpendLogRow:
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
            "metadata": SpendLogMetadata(litellm_call_id=TURN.call_id).model_dump(),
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
    back the way the proxy's JSON would be, so the checks run on the real clients."""

    bodies: Mapping[str, BaseModel]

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
        return pytest.fail(f"the checks only read, yet sent POST {path}")

    def stream(self, path: str, *, headers: BaseModel, json: BaseModel) -> StreamingResponse:
        return pytest.fail(f"the checks only read, yet streamed {path}")

    def open_stream(self, path: str, *, headers: BaseModel, json: BaseModel) -> StreamHead:
        return pytest.fail(f"the checks only read, yet streamed {path}")

    def stream_binary(
        self, path: str, *, headers: BaseModel, json: BaseModel, chunk_size: int = 8192
    ) -> BinaryStream:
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

    def put[R: BaseModel](
        self, path: str, *, headers: BaseModel, json: BaseModel, response_type: type[R]
    ) -> Result[R]:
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
            "counts 1 requests for the 2 spend rows",
            id="export_skips_a_row",
        ),
        pytest.param(
            _proxy((TURN_ROW,), export=(1, TOTAL * 2)), "aggregated spend", id="export_spend_drifts"
        ),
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
