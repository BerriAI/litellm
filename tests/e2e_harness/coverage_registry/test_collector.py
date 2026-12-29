"""Tests for the coverage-registry tooling: pure logic plus a registry canary.

No `e2e` marker, so these run without a proxy. They exercise the coverage math and
the registry loader, and guard the checked-in registry against schema drift and
duplicate ids.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverage_registry.collector import (
    UI_DECLARATION_FILE,
    CliArgs,
    collect_markers,
    compute_coverage,
    covered_ids,
    exit_code,
    load_ui_declarations,
    render,
    render_json,
    render_loki,
    render_prometheus,
    scan_covers_markers,
)
from coverage_registry.registry import load_registry
from coverage_registry.schema import (
    GuardrailCell,
    LlmCell,
    LlmEndpoint,
    LoggingCell,
    MgmtCell,
    Tier,
    loki_module_label,
)


def _llm(cell_id: str, tier: Tier, subject_endpoint: LlmEndpoint = "chat_completions") -> LlmCell:
    return LlmCell(
        id=cell_id,
        module="llm",
        tier=tier,
        assertions=("works",),
        source="test",
        subject_endpoint=subject_endpoint,
        route="openai",
        capability="basic",
        streaming="nonstream",
    )


def test_compute_coverage_counts_covered_p0_and_gaps() -> None:
    cells = (_llm("llm.a", Tier.P0), _llm("llm.b", Tier.P0), _llm("llm.c", Tier.P1))
    report = compute_coverage(cells, frozenset({"llm.a"}))
    assert (report.total, report.covered) == (3, 1)
    assert (report.p0_total, report.p0_covered) == (2, 1)
    assert report.p0_gaps == ("llm.b",)
    assert report.orphan_markers == ()


def test_orphan_marker_is_reported_not_counted() -> None:
    cells = (_llm("llm.a", Tier.P0),)
    report = compute_coverage(cells, frozenset({"llm.a", "llm.ghost"}))
    assert report.covered == 1
    assert report.orphan_markers == ("llm.ghost",)


def test_cell_claimed_only_by_a_skipped_test_is_uncovered() -> None:
    cells = (_llm("llm.a", Tier.P0), _llm("llm.b", Tier.P0))
    report = compute_coverage(cells, frozenset({"llm.a"}), skipped_only=frozenset({"llm.b"}))
    assert (report.covered, report.p0_covered) == (1, 1)
    assert report.p0_gaps == ("llm.b",)
    assert report.skipped_markers == ("llm.b",)
    assert "only by skipped tests" in render(report)
    assert '"skipped_markers": [\n    "llm.b"\n  ]' in render_json(report)
    assert "litellm_e2e_coverage_skipped_markers 1" in render_prometheus(report)


def test_skipped_marker_outside_the_registry_is_still_an_orphan() -> None:
    report = compute_coverage((_llm("llm.a", Tier.P0),), frozenset(), skipped_only=frozenset({"llm.ghost"}))
    assert report.orphan_markers == ("llm.ghost",)
    assert report.skipped_markers == ()


def test_logging_and_guardrail_roll_up_into_one_module() -> None:
    cells = (
        LoggingCell(
            id="logging.x",
            module="logging",
            tier=Tier.P0,
            assertions=("logs_spend",),
            source="t",
            event="success",
            exercised_on=("chat_completions",),
        ),
        GuardrailCell(
            id="guardrail.y",
            module="guardrail",
            tier=Tier.P1,
            assertions=("blocks",),
            source="t",
            hook_point="pre_call",
            exercised_on=("chat_completions",),
        ),
    )
    report = compute_coverage(cells, frozenset())
    logging_and_guardrails = next(m for m in report.modules if m.module == "Logging & Guardrails")
    assert logging_and_guardrails.total == 2


def test_llm_cells_roll_up_by_core_endpoint() -> None:
    cells = (
        _llm("llm.chat", Tier.P0, "chat_completions"),
        _llm("llm.messages", Tier.P0, "messages"),
        _llm("llm.responses", Tier.P1, "responses"),
        _llm("llm.batches", Tier.P0, "batches"),
        _llm("llm.realtime", Tier.P1, "realtime"),
    )
    report = compute_coverage(cells, frozenset({"llm.chat", "llm.batches"}))

    core = next(m for m in report.modules if m.module == "Core LLMs")
    non_core = next(m for m in report.modules if m.module == "Non-Core LLMs")

    assert (core.total, core.covered, core.p0_total, core.p0_covered) == (3, 1, 2, 1)
    assert (
        non_core.total,
        non_core.covered,
        non_core.p0_total,
        non_core.p0_covered,
    ) == (2, 1, 1, 1)


def test_text_render_uses_plain_coverage_language() -> None:
    report = compute_coverage(
        (_llm("llm.chat", Tier.P0), _llm("llm.batches", Tier.P0, "batches")),
        frozenset({"llm.chat"}),
    )

    text = render(report)

    assert "COVERAGE" in text
    assert "Headline coverage: 1/2  (50.0%)" in text
    assert "P0 COVERED" not in text


def test_json_render_exposes_module_coverage_for_grafana_jobs() -> None:
    report = compute_coverage(
        (_llm("llm.chat", Tier.P0), _llm("llm.batches", Tier.P0, "batches")),
        frozenset({"llm.chat"}),
    )

    payload = render_json(report)

    assert '"coverage_percent": 50.0' in payload
    assert '"module": "Core LLMs"' in payload
    assert '"module": "Non-Core LLMs"' in payload


def test_prometheus_render_exposes_module_coverage_timeseries() -> None:
    report = compute_coverage(
        (_llm("llm.chat", Tier.P0), _llm("llm.batches", Tier.P0, "batches")),
        frozenset({"llm.chat"}),
    )

    metrics = render_prometheus(report)

    assert 'litellm_e2e_coverage_cells{module="Core LLMs",state="covered"} 1' in metrics
    assert 'litellm_e2e_coverage_percent{module="Core LLMs"} 100.000000' in metrics
    assert 'litellm_e2e_coverage_percent{module="Non-Core LLMs"} 0.000000' in metrics
    assert "litellm_e2e_coverage_orphan_markers 0" in metrics


def test_loki_render_exposes_exact_stdout_lines_for_loki() -> None:
    report = compute_coverage(
        (_llm("llm.chat", Tier.P0), _llm("llm.batches", Tier.P0, "batches")),
        frozenset({"llm.chat"}),
    )

    lines = render_loki(report).splitlines()

    assert len(lines) == 1 + len(report.modules)
    assert lines[0] == "COVERAGE_TOTAL percent=50.0 covered=1 total=2"
    assert lines[1] == "COVERAGE_MODULE module=core_llms percent=100.0 covered=1 total=1"
    assert lines[2] == "COVERAGE_MODULE module=non_core_llms percent=0.0 covered=0 total=1"
    assert [line.split("module=", 1)[1].split(" ", 1)[0] for line in lines[1:]] == [
        loki_module_label(module.module) for module in report.modules
    ]
    assert all(" " not in line.split("module=", 1)[1].split(" ", 1)[0] for line in lines[1:])


_MARKED_TESTS = """
import pytest


@pytest.mark.covers("llm.runs")
def test_runs() -> None:
    pass


@pytest.mark.skip(reason="stage red: product gap")
@pytest.mark.covers("llm.skipped")
def test_skipped() -> None:
    pass


@pytest.mark.skipif(True, reason="credentials absent in this environment")
@pytest.mark.covers("llm.skipif_true")
def test_skipif_true() -> None:
    pass


@pytest.mark.skipif(False, reason="credentials present in this environment")
@pytest.mark.covers("llm.skipif_false")
def test_skipif_false() -> None:
    pass


@pytest.mark.skipif("True")
@pytest.mark.covers("llm.skipif_string")
def test_skipif_string_condition() -> None:
    pass


@pytest.mark.covers("llm.shared")
def test_shared_cell_runs() -> None:
    pass


@pytest.mark.skip(reason="stage red: product gap")
@pytest.mark.covers("llm.shared")
def test_shared_cell_skipped() -> None:
    pass
"""

_MODULE_LEVEL_SKIP = """
import pytest

pytestmark = pytest.mark.skipif(True, reason="whole module needs a session fixture")


@pytest.mark.covers("llm.module_skipped")
def test_module_level_skip() -> None:
    pass
"""


def test_collection_counts_only_markers_on_tests_that_would_run(
    tmp_path: Path,
) -> None:
    """The collect-only pass is the numerator, so a test pytest would skip must not
    contribute its cell. A cell stays covered as long as one runnable test claims it."""
    (tmp_path / "test_marked.py").write_text(_MARKED_TESTS)
    (tmp_path / "test_module_skip.py").write_text(_MODULE_LEVEL_SKIP)

    markers = collect_markers(tmp_path)

    assert markers.covered == frozenset({"llm.runs", "llm.skipif_false", "llm.shared"})
    assert markers.skipped_only == frozenset(
        {"llm.skipped", "llm.skipif_true", "llm.skipif_string", "llm.module_skipped"}
    )
    assert markers.collection_errors == ()


def test_real_registry_loads_and_ids_are_unique() -> None:
    cells = load_registry()
    ids = [c.id for c in cells]
    assert len(cells) > 250
    assert len(ids) == len(set(ids))
    assert any(c.id == "logging.prometheus.success.exports_metric" for c in cells)


def test_load_registry_rejects_duplicate_ids(tmp_path: Path) -> None:
    row = (
        "- {id: llm.dup, module: llm, tier: P0, assertions: [works], source: t, "
        "subject_endpoint: chat_completions, route: openai, capability: basic, streaming: nonstream}\n"
    )
    (tmp_path / "a.yaml").write_text(row)
    (tmp_path / "b.yaml").write_text(row)
    with pytest.raises(ValueError, match="duplicate cell ids"):
        load_registry(tmp_path)


def test_registry_has_no_anthropic_embeddings_row() -> None:
    """Anthropic ships no embeddings API and litellm has no handler for one, so a
    row asserting it can never pass. An unreachable row inflates the denominator
    forever."""
    llm_cells = tuple(c for c in load_registry() if isinstance(c, LlmCell))
    assert not [c for c in llm_cells if c.subject_endpoint == "embeddings" and c.route == "anthropic"]


def _write(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def _absent(tmp_path: Path) -> Path:
    return tmp_path / "no-ui-declaration.yaml"


def test_marker_on_a_deselected_test_still_counts(tmp_path: Path) -> None:
    """A cell is covered when a test declaring it exists. `tests/e2e/load/conftest.py`
    deselects the weekly anomaly test unless an env var is set, and a conftest that
    drops items must not be able to move the coverage number."""
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n\n"
        "def pytest_collection_modifyitems(config, items):\n"
        "    dropped = [i for i in items if i.get_closest_marker('gated') is not None]\n"
        "    config.hook.pytest_deselected(items=dropped)\n"
        "    items[:] = [i for i in items if i.get_closest_marker('gated') is None]\n",
    )
    _write(
        tmp_path / "test_gated.py",
        "import pytest\n\n\n"
        "@pytest.mark.gated\n"
        "@pytest.mark.covers('llm.gated.cell')\n"
        "def test_gated() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))
    ids, errors = result.ids, result.collection_errors

    assert "llm.gated.cell" in ids
    assert errors == ()


def test_marker_behind_an_optional_dependency_guard_still_counts(tmp_path: Path) -> None:
    """`tests/e2e/mcp/test_mcp_chat_completion_oauth_e2e.py` sits behind
    `pytest.importorskip`, so on a runner without the optional dep the module is
    never imported and pytest reports no items for it. Its cells still exist."""
    _write(
        tmp_path / "test_optional.py",
        "import pytest\n\n"
        "pytest.importorskip('a_package_that_is_not_installed_anywhere')\n\n\n"
        "@pytest.mark.covers('mcp.optional.cell')\n"
        "def test_optional() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))
    ids, errors = result.ids, result.collection_errors

    assert "mcp.optional.cell" in ids
    assert errors == ()


def test_marker_on_a_skipped_test_does_not_count_despite_the_source_scan(
    tmp_path: Path,
) -> None:
    """The source scan sees every marker, skipped or not, so the collect-only pass
    has to take back the cells only skipped tests claim. A cell a runnable test
    also claims stays covered."""
    _write(tmp_path / "test_marked_and_scanned.py", _MARKED_TESTS)
    _write(tmp_path / "test_module_skip_and_scanned.py", _MODULE_LEVEL_SKIP)

    result = covered_ids(tmp_path, _absent(tmp_path))

    assert result.ids == frozenset({"llm.runs", "llm.skipif_false", "llm.shared"})
    assert result.skipped_only == frozenset(
        {"llm.skipped", "llm.skipif_true", "llm.skipif_string", "llm.module_skipped"}
    )
    assert result.collection_errors == ()


def test_ui_declaration_keeps_a_cell_whose_only_pytest_test_is_skipped(
    tmp_path: Path,
) -> None:
    declaration = _ui_suite(tmp_path, title="Update key TPM and RPM limits")
    _write(
        tmp_path / "test_skipped_beside_ui.py",
        "import pytest\n\n\n"
        "@pytest.mark.skip(reason='stage red')\n"
        "@pytest.mark.covers('mgmt.key.update.happy_path')\n"
        "def test_skipped() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, declaration)

    assert result.ids == frozenset({"mgmt.key.update.happy_path"})
    assert result.skipped_only == frozenset()


def test_collection_that_never_runs_is_reported_as_a_collection_error(
    tmp_path: Path,
) -> None:
    """A conftest that fails to import stops pytest before any item is collected, so
    no skip mark is read. The source scan still counts, which makes the lost skip
    state invisible unless the aborted pass is reported."""
    _write(
        tmp_path / "conftest.py",
        "import a_package_that_is_not_installed_anywhere  # noqa: F401\n",
    )
    _write(
        tmp_path / "test_behind_broken_conftest.py",
        "import pytest\n\n\n"
        "@pytest.mark.skip(reason='stage red')\n"
        "@pytest.mark.covers('llm.unreadable.cell')\n"
        "def test_unreadable() -> None:\n"
        "    pass\n",
    )

    errors = covered_ids(tmp_path, _absent(tmp_path)).collection_errors

    assert any("pytest collection did not run" in error for error in errors)


_DESELECTING_CONFTEST = (
    "import pytest\n\n\n"
    "def pytest_collection_modifyitems(config, items):\n"
    "    dropped = [i for i in items if i.get_closest_marker('gated') is not None]\n"
    "    config.hook.pytest_deselected(items=dropped)\n"
    "    items[:] = [i for i in items if i.get_closest_marker('gated') is None]\n"
)


def test_import_time_marker_on_a_deselected_test_still_counts(tmp_path: Path) -> None:
    """`batches/test_managed_files_enforcement_e2e.py` passes its ids as module
    constants and is deselected unless an env var is set. The source scan cannot
    read a name, so the collect-only pass has to see the test before the conftest
    drops it."""
    _write(tmp_path / "conftest.py", _DESELECTING_CONFTEST)
    _write(
        tmp_path / "test_gated_constant.py",
        "import pytest\n\n"
        "ROW = 'llm.gated.' + 'constant'\n\n\n"
        "@pytest.mark.gated\n"
        "@pytest.mark.covers(ROW)\n"
        "def test_gated_constant() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))

    assert result.ids == frozenset({"llm.gated.constant"})
    assert result.collection_errors == ()


def test_a_skipped_test_does_not_take_back_a_cell_a_deselected_test_claims(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "conftest.py", _DESELECTING_CONFTEST)
    _write(
        tmp_path / "test_gated_beside_skip.py",
        "import pytest\n\n\n"
        "@pytest.mark.gated\n"
        "@pytest.mark.covers('llm.shared.gated')\n"
        "def test_gated() -> None:\n"
        "    pass\n\n\n"
        "@pytest.mark.skip(reason='stage red')\n"
        "@pytest.mark.covers('llm.shared.gated')\n"
        "def test_skipped() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))

    assert result.ids == frozenset({"llm.shared.gated"})
    assert result.skipped_only == frozenset()


def test_a_skipped_test_does_not_take_back_a_cell_an_unimportable_module_claims(
    tmp_path: Path,
) -> None:
    """A module behind `pytest.importorskip` produces no test, so nobody can tell
    whether its test would run. Its cell stays covered even when the only collected
    test claiming the same cell is skipped."""
    _write(
        tmp_path / "test_optional_beside_skip.py",
        "import pytest\n\n"
        "pytest.importorskip('a_package_that_is_not_installed_anywhere')\n\n\n"
        "@pytest.mark.covers('mcp.shared.optional')\n"
        "def test_optional() -> None:\n"
        "    pass\n",
    )
    _write(
        tmp_path / "test_skip_beside_optional.py",
        "import pytest\n\n\n"
        "@pytest.mark.skip(reason='stage red')\n"
        "@pytest.mark.covers('mcp.shared.optional')\n"
        "def test_skipped() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))

    assert result.ids == frozenset({"mcp.shared.optional"})
    assert result.skipped_only == frozenset()


def test_a_deselected_test_marked_skip_still_gives_its_cell_back(tmp_path: Path) -> None:
    _write(tmp_path / "conftest.py", _DESELECTING_CONFTEST)
    _write(
        tmp_path / "test_gated_and_skipped.py",
        "import pytest\n\n\n"
        "@pytest.mark.gated\n"
        "@pytest.mark.skip(reason='stage red')\n"
        "@pytest.mark.covers('llm.gated.skipped')\n"
        "def test_gated_and_skipped() -> None:\n"
        "    pass\n",
    )

    result = covered_ids(tmp_path, _absent(tmp_path))

    assert result.ids == frozenset()
    assert result.skipped_only == frozenset({"llm.gated.skipped"})


def test_markers_built_at_import_time_still_count(tmp_path: Path) -> None:
    """`batches/test_batches_e2e.py` computes its ids from a helper, so the source
    text alone cannot see them; the collect-only pytest pass has to stay."""
    _write(
        tmp_path / "test_dynamic.py",
        "import pytest\n\n\n"
        "def cells() -> tuple[str, ...]:\n"
        "    return ('llm.' + 'dynamic.cell',)\n\n\n"
        "@pytest.mark.parametrize(\n"
        "    'case', [pytest.param('a', marks=pytest.mark.covers(*cells()))]\n"
        ")\n"
        "def test_dynamic(case: str) -> None:\n"
        "    pass\n",
    )

    assert "llm.dynamic.cell" in covered_ids(tmp_path, _absent(tmp_path)).ids


def test_module_that_cannot_be_imported_is_reported_as_a_collection_error(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "test_broken.py",
        "import a_package_that_is_not_installed_anywhere  # noqa: F401\n",
    )

    errors = covered_ids(tmp_path, _absent(tmp_path)).collection_errors

    assert any("test_broken.py" in error for error in errors)


def test_unparseable_source_is_reported_rather_than_silently_dropped(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "test_syntax.py", "def test_x(:\n")

    ids, errors = scan_covers_markers(tmp_path)

    assert ids == frozenset()
    assert any("test_syntax.py" in error for error in errors)


_KEYS_SPEC = """import { test, expect } from "@playwright/test";

test.describe("Proxy Admin - Keys", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH });

  test("Update key TPM and RPM limits", async ({ page }) => {
    await page.getByRole("button", { name: "Save Changes" }).click();
  });

  test.skip(!process.env.LITELLM_LICENSE, "proxy is running unlicensed");
});
"""

_UI_CELL = MgmtCell(
    id="mgmt.key.update.happy_path",
    module="mgmt",
    tier=Tier.P0,
    assertions=("happy_path",),
    source="t",
    surface="ui",
)


def _ui_suite(tmp_path: Path, *, spec: str = _KEYS_SPEC, title: str) -> Path:
    """A miniature ui/ suite: one spec plus a declaration claiming `title` in it."""
    _write(tmp_path / "ui" / "tests" / "proxy-admin" / "keys.spec.ts", spec)
    declaration = tmp_path / "ui" / "coverage.yaml"
    _write(
        declaration,
        "covers:\n"
        "  - id: mgmt.key.update.happy_path\n"
        "    spec: tests/proxy-admin/keys.spec.ts\n"
        f"    test: {json.dumps(title)}\n",
    )
    return declaration


def test_ui_declaration_feeds_the_covered_set(tmp_path: Path) -> None:
    """The TypeScript Playwright suite emits no pytest markers, so its cells reach
    the numerator through a checked-in declaration file instead."""
    declaration = _ui_suite(tmp_path, title="Update key TPM and RPM limits")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset({"mgmt.key.update.happy_path"})
    assert declared.unresolved == ()
    assert compute_coverage((_UI_CELL,), covered_ids(tmp_path, declaration).ids).covered == 1


def test_ui_declaration_stops_counting_when_its_test_is_renamed(
    tmp_path: Path,
) -> None:
    """Renaming or deleting the Playwright test must drop the cell out of the
    numerator, so a claim here can never outlive the test that backs it."""
    declaration = _ui_suite(tmp_path, title="Update key TPM and RPM limits (renamed)")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset()
    assert declared.unresolved == (
        "mgmt.key.update.happy_path: tests/proxy-admin/keys.spec.ts has no test "
        "titled 'Update key TPM and RPM limits (renamed)'",
    )
    report = compute_coverage((_UI_CELL,), declared.ids, stale_ui_declarations=declared.unresolved)
    assert report.covered == 0
    assert "no test titled" in render(report)


def test_ui_declaration_stops_counting_when_its_spec_is_deleted(
    tmp_path: Path,
) -> None:
    declaration = tmp_path / "ui" / "coverage.yaml"
    _write(
        declaration,
        "covers:\n"
        "  - id: mgmt.key.update.happy_path\n"
        "    spec: tests/proxy-admin/keys.spec.ts\n"
        "    test: Update key TPM and RPM limits\n",
    )

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset()
    assert declared.unresolved == ("mgmt.key.update.happy_path: spec tests/proxy-admin/keys.spec.ts does not exist",)


_SPEC_WITH_DYNAMIC_SIBLING = """import { test } from "@playwright/test";

test(`${segment}: sidebar nav and reload`, async ({ page }) => {});

test("Update key rate limits", async ({ page }) => {});
"""


def test_a_dynamic_sibling_title_does_not_exempt_the_rest_of_the_spec(
    tmp_path: Path,
) -> None:
    """The exemption is per declaration, never per file. A renamed literal test
    must still fail even when an interpolated title sits beside it in the same
    spec, otherwise one templated title switches validation off for the file."""
    declaration = _ui_suite(
        tmp_path,
        spec=_SPEC_WITH_DYNAMIC_SIBLING,
        title="Update key TPM and RPM limits",
    )

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset()
    assert declared.unresolved == (
        "mgmt.key.update.happy_path: tests/proxy-admin/keys.spec.ts has no test titled 'Update key TPM and RPM limits'",
    )


def test_an_interpolated_title_is_matched_by_its_literal_segments(
    tmp_path: Path,
) -> None:
    """An interpolated title is still checked as far as it can be: the declared
    title has to be one the template could actually have produced."""
    declaration = _ui_suite(
        tmp_path,
        spec=_SPEC_WITH_DYNAMIC_SIBLING,
        title="api-keys: sidebar nav and reload",
    )

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset({"mgmt.key.update.happy_path"})
    assert declared.unresolved == ()


def test_a_title_the_template_cannot_produce_is_rejected(tmp_path: Path) -> None:
    declaration = _ui_suite(
        tmp_path,
        spec=_SPEC_WITH_DYNAMIC_SIBLING,
        title="api-keys: some other flow entirely",
    )

    assert load_ui_declarations(declaration).ids == frozenset()


def test_a_wholly_interpolated_title_backs_no_declaration(tmp_path: Path) -> None:
    """A title that is nothing but interpolation would match anything, so it is
    not allowed to satisfy a row; the contributor has to give the test a title
    with something literal in it."""
    spec = 'import { test } from "@playwright/test";\n\ntest(`${title}`, async ({ page }) => {});\n'
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    assert load_ui_declarations(declaration).ids == frozenset()


def test_a_commented_out_test_backs_no_declaration(tmp_path: Path) -> None:
    """Commenting a test out while debugging and forgetting to restore it leaves
    the title sitting in the source. It must not keep the cell counted."""
    spec = (
        'import { test } from "@playwright/test";\n\n'
        '// test("Update key TPM and RPM limits", async ({ page }) => {});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    assert load_ui_declarations(declaration).ids == frozenset()


def test_a_block_commented_test_backs_no_declaration(tmp_path: Path) -> None:
    spec = (
        'import { test } from "@playwright/test";\n\n'
        "/*\n"
        'test("Update key TPM and RPM limits", async ({ page }) => {});\n'
        "*/\n"
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    assert load_ui_declarations(declaration).ids == frozenset()


def test_a_title_containing_a_url_still_validates(tmp_path: Path) -> None:
    """Stripping comments must not touch `//` inside a string. A false negative
    here would be worse than the commented-out case it guards against."""
    title = "redirects to https://example.com/ui after login"
    spec = f'import {{ test }} from "@playwright/test";\n\ntest("{title}", async ({{ page }}) => {{}});\n'
    declaration = _ui_suite(tmp_path, spec=spec, title=title)

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset({"mgmt.key.update.happy_path"})
    assert declared.unresolved == ()


def test_a_comment_does_not_swallow_the_titles_after_it(tmp_path: Path) -> None:
    """An apostrophe in a comment must not open a string that eats the rest of the
    file; the real specs are full of comments like this one."""
    spec = (
        'import { test } from "@playwright/test";\n\n'
        "// antd's dropdown renders off-viewport during the open animation\n"
        "/* the modal's footer button text varies between versions */\n"
        'test("Update key TPM and RPM limits", async ({ page }) => {});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    assert load_ui_declarations(declaration).ids == frozenset({"mgmt.key.update.happy_path"})


@pytest.mark.parametrize(
    "literal",
    [
        """const snippet = 'test("Update key TPM and RPM limits", async () => {})';""",
        """const snippet = "test('Update key TPM and RPM limits', async () => {})";""",
        """const snippet = `test("Update key TPM and RPM limits", async () => {})`;""",
        """const pattern = /test("Update key TPM and RPM limits", /;""",
        """expect(source).toMatch(/test\\("Update key TPM and RPM limits", /);""",
        """const shape = () => { return /test("Update key TPM and RPM limits", /; };""",
        """const kind = typeof /test("Update key TPM and RPM limits", /;""",
        """const joined = prefix + /test("Update key TPM and RPM limits", /.source;""",
        """if (strict) /test("Update key TPM and RPM limits", /.exec(source);""",
        """function shape() {}\n/test("Update key TPM and RPM limits", /.exec(source);""",
        """/test("Update key TPM and RPM limits", /.exec(source);""",
        """function shape(): void {}\n/test("Update key TPM and RPM limits", /.exec(source);""",
        """class Shape<T> {}\n/test("Update key TPM and RPM limits", /.exec(source);""",
        """switch (kind) { case 1: { break; }\n/test("Update key TPM and RPM limits", /.exec(source); }""",
        """const matches = (line: string) => /test("Update key TPM and RPM limits", /.test(line);""",
        """const matches = line => /test("Update key TPM and RPM limits", /.test(line);""",
        """export default /test("Update key TPM and RPM limits", /;""",
        """export default !/test("Update key TPM and RPM limits", /.test(source);""",
        """const ready = loaded\n!/test("Update key TPM and RPM limits", /.test(source) && run();""",
        """const share = total! / 2; // test("Update key TPM and RPM limits", async () => {});""",
        """const share = count++ / 2; // test("Update key TPM and RPM limits", async () => {});""",
        """const share = { wide: 4 }.wide / 2; /* test("Update key TPM and RPM limits", async () => {}); */""",
        """const share = { wide: 4 } / 2; // test("Update key TPM and RPM limits", async () => {});""",
        """const share = total! / 2; const path = "a/b"; const snippet = 'test("Update key TPM and RPM limits", ';""",
        """const quoted = /"/; const snippet = 'test("Update key TPM and RPM limits", async () => {})';""",
    ],
    ids=[
        "single-quoted",
        "double-quoted",
        "template",
        "regex",
        "regex-argument",
        "regex-after-return",
        "regex-after-typeof",
        "regex-after-operator",
        "regex-after-if-head",
        "regex-after-block",
        "regex-opening-a-statement",
        "regex-after-a-typed-function-body",
        "regex-after-a-generic-class-body",
        "regex-after-a-case-block",
        "regex-as-an-arrow-body",
        "regex-as-an-arrow-body-with-a-bare-parameter",
        "regex-after-export-default",
        "regex-after-a-negation-following-a-keyword",
        "regex-after-a-negation-on-a-new-line",
        "comment-after-a-non-null-division",
        "comment-after-a-postfix-increment-division",
        "comment-after-an-object-literal-division",
        "comment-after-a-divided-object-literal",
        "string-after-a-non-null-division",
        "string-after-a-regex-holding-a-quote",
    ],
)
def test_text_shaped_like_a_test_call_inside_a_literal_backs_no_declaration(tmp_path: Path, literal: str) -> None:
    """Only a real call is a test. The same characters inside a string, a template
    or a regex are data, so they must not keep a renamed test's cell counted."""
    spec = (
        'import { test } from "@playwright/test";\n\n'
        f"{literal}\n\n"
        'test("Update key rate limits", async ({ page }) => {});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset()
    assert len(declared.unresolved) == 1


def test_a_real_test_after_a_division_and_a_regex_still_validates(tmp_path: Path) -> None:
    spec = (
        'import { test } from "@playwright/test";\n\n'
        "const half = total / 2;\n"
        "const digits = /[0-9/]+/g;\n"
        "const ratio = (a + b) / c / d;\n\n"
        'test("Update key TPM and RPM limits", async ({ page }) => {});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset({"mgmt.key.update.happy_path"})
    assert declared.unresolved == ()


@pytest.mark.parametrize(
    "statement",
    [
        "const ratio = (a + b) / 2;",
        "const share = totals[0] / 2;",
        "const share = limits.in / 2;",
        "const share = 10 / 2;",
        "const share = `${total}`.length / 2;",
        "const share = total! / 2;",
        "const share = count++ / 2;",
        "const share = ({ wide: 4 }) / 2;",
        "const share = total ! / 2;",
        "const share = total /* known */ ! / 2;",
        """function shape() {} (/"/).test(source);""",
    ],
    ids=[
        "after-a-call-paren",
        "after-an-index",
        "after-a-keyword-named-member",
        "after-a-number",
        "after-a-template",
        "after-a-non-null-assertion",
        "after-a-postfix-increment",
        "after-a-parenthesised-object",
        "after-a-spaced-non-null-assertion",
        "after-a-non-null-assertion-behind-a-comment",
        "after-a-parenthesised-regex-following-a-block",
    ],
)
def test_a_division_does_not_hide_the_test_sharing_its_line(tmp_path: Path, statement: str) -> None:
    """A `/` after a value divides. Reading it as a regex opener would blank the
    code up to the next `/` on the line, and the real test along with it."""
    spec = (
        'import { test } from "@playwright/test";\n\n'
        f'{statement} test("Update key TPM and RPM limits", async ({{ page }}) => {{ return page.width / 2; }});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset({"mgmt.key.update.happy_path"})
    assert declared.unresolved == ()


def test_a_test_only_one_reading_of_a_brace_sees_is_reported_as_unconfirmed(tmp_path: Path) -> None:
    """A regex opening a statement after a block is a division under the other
    reading of the `}`, where its quote swallows the test beside it. The row is
    held back, and the reason says the spec is ambiguous, not that the test is gone."""
    spec = (
        'import { test } from "@playwright/test";\n\n'
        "function shape() {}\n"
        '/"/.test(source); test("Update key TPM and RPM limits", async ({ page }) => {});\n'
    )
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    declared = load_ui_declarations(declaration)

    assert declared.ids == frozenset()
    assert len(declared.unresolved) == 1
    assert "cannot be confirmed" in declared.unresolved[0]
    assert "no test titled" not in declared.unresolved[0]


def test_a_title_assembled_from_variables_backs_no_declaration(
    tmp_path: Path,
) -> None:
    spec = 'import { test } from "@playwright/test";\n\ntest(TITLE, async ({ page }) => {});\n'
    declaration = _ui_suite(tmp_path, spec=spec, title="Update key TPM and RPM limits")

    assert load_ui_declarations(declaration).ids == frozenset()


def test_stale_ui_declaration_fails_strict(tmp_path: Path) -> None:
    """A dead declaration and an unknown cell id are the same failure: the tree no
    longer supports what the registry claims. Both must fail --strict."""
    declaration = _ui_suite(tmp_path, title="Update key TPM and RPM limits (renamed)")
    declared = load_ui_declarations(declaration)
    report = compute_coverage((_UI_CELL,), declared.ids, stale_ui_declarations=declared.unresolved)
    strict = CliArgs(format="text", strict=True, fail_on_collection_errors=False)
    lenient = CliArgs(format="text", strict=False, fail_on_collection_errors=False)

    assert exit_code(report, strict) == 1
    assert exit_code(report, lenient) == 0


def test_ui_declaration_id_outside_the_registry_is_an_orphan(tmp_path: Path) -> None:
    declaration = _ui_suite(tmp_path, title="Update key TPM and RPM limits")
    _write(
        declaration,
        "covers:\n"
        "  - id: mgmt.key.typo.happy_path\n"
        "    spec: tests/proxy-admin/keys.spec.ts\n"
        "    test: Update key TPM and RPM limits\n",
    )

    report = compute_coverage((_llm("llm.a", Tier.P0),), load_ui_declarations(declaration).ids)

    assert report.covered == 0
    assert report.orphan_markers == ("mgmt.key.typo.happy_path",)


def test_missing_ui_declaration_claims_nothing(tmp_path: Path) -> None:
    declared = load_ui_declarations(_absent(tmp_path))
    assert (declared.ids, declared.unresolved) == (frozenset(), ())


def test_checked_in_ui_declaration_resolves_and_names_real_registry_cells() -> None:
    registry_ids = frozenset(c.id for c in load_registry())
    declared = load_ui_declarations(UI_DECLARATION_FILE)
    assert declared.unresolved == ()
    assert declared.ids <= registry_ids
