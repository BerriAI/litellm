from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from pydantic import TypeAdapter, ValidationError
from codex.compat_results import CellResult, Failed, KnownGap, NotTested, Outcome, Passed, append_result
from codex.matrix_builder import (
    BUILD_REFUSED_EXIT_CODE,
    OUT_OF_ORDER_EXIT_CODE,
    REGRESSION_EXIT_CODE,
    UNMERGED_EXIT_CODE,
    Matrix,
    MatrixRow,
    aggregate,
    build_matrix,
    find_regressions,
    git_is_ancestor,
    git_is_merged,
    main,
    setup_columns,
)
from codex.setups import SETUPS

CLAUDE_CODE_SAMPLE: Final = (
    Path(__file__).resolve().parents[2] / "e2e" / "claude_code" / "sample_compatibility-matrix.json"
)
GENERATED_AT: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)
JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
JSON_OBJECTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
PUBLISHED_COMMIT: Final = "a" * 40
NEWER_COMMIT: Final = "b" * 40
OLDER_COMMIT: Final = "9" * 40
UNFETCHED_COMMIT: Final = "c" * 40
UNMERGED_COMMIT: Final = "d" * 40
ORIGIN_DOWN_COMMIT: Final = "e" * 40
VISION_OPENAI: Final = "test_vision_e2e.py::TestCodexVision::test_cell[openai]"
GIT_IDENTITY: Final = MappingProxyType(
    {
        **os.environ,
        "GIT_AUTHOR_NAME": "Codex table test",
        "GIT_AUTHOR_EMAIL": "codex-table-test@example.com",
        "GIT_COMMITTER_NAME": "Codex table test",
        "GIT_COMMITTER_EMAIL": "codex-table-test@example.com",
    }
)


def _result(nodeid: str, outcome: Outcome, *, row: str = "vision", setup: str = "openai") -> CellResult:
    return CellResult(nodeid=nodeid, row=row, row_name=row.capitalize(), setup=setup, outcome=outcome)


def _matrix(cells: MappingProxyType[tuple[str, str], Outcome], *, litellm_version: str = PUBLISHED_COMMIT) -> Matrix:
    rows: Final = sorted(frozenset(row for row, _ in cells))
    return Matrix(
        schema_version="1",
        generated_at=GENERATED_AT.isoformat(),
        litellm_version=litellm_version,
        codex_version="0.1.0",
        providers=tuple(sorted(frozenset(column for _, column in cells))),
        features=tuple(
            MatrixRow(
                id=row,
                name=row.capitalize(),
                providers=MappingProxyType(
                    {column: outcome for (cell_row, column), outcome in cells.items() if cell_row == row}
                ),
            )
            for row in rows
        ),
    )


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    (
        ((Passed(), Failed(error="a"), Failed(error="b")), Failed(error="a; b")),
        ((Passed(), KnownGap(reason="no search route")), KnownGap(reason="no search route")),
        ((NotTested(reason="no credentials"), Passed()), Passed()),
        (
            (Passed(first_attempt_error="502"), Passed(), Passed(first_attempt_error="timed out")),
            Passed(first_attempt_error="502; timed out"),
        ),
        ((Failed(error="401"), Passed(first_attempt_error="502")), Failed(error="401")),
        (
            (
                KnownGap(reason="drops search", first_attempt_error="codex exited 101"),
                Passed(first_attempt_error="502"),
            ),
            KnownGap(reason="drops search", first_attempt_error="codex exited 101; 502"),
        ),
        ((NotTested(reason="no credentials"),), NotTested(reason="no credentials")),
        ((), NotTested()),
    ),
)
def test_a_cell_is_as_bad_as_its_worst_test(outcomes: tuple[Outcome, ...], expected: Outcome) -> None:
    assert aggregate(outcomes) == expected


@pytest.mark.parametrize(
    ("attempts", "expected"),
    (
        (((Failed(error="502"), Passed()),), Passed(first_attempt_error="502")),
        (((Failed(error="502"),), (Passed(),)), Passed(first_attempt_error="502")),
        (
            ((Failed(error="codex exited 101"), KnownGap(reason="drops search")),),
            KnownGap(reason="drops search", first_attempt_error="codex exited 101"),
        ),
        (((Failed(error="codex exited 101"),), (KnownGap(reason="drops search"),)), Failed(error="codex exited 101")),
        (((Passed(),), (Failed(error="timed out"),)), Failed(error="timed out")),
        (((Failed(error="429"),), (NotTested(reason="no AWS credentials"),)), Failed(error="429")),
        (((Failed(error="429"),), (NotTested(),), (Passed(),)), Passed(first_attempt_error="429")),
        (((Passed(),),), Passed()),
    ),
)
def test_the_last_attempt_of_a_test_decides_its_cell(
    attempts: tuple[tuple[Outcome, ...], ...], expected: Outcome
) -> None:
    matrix: Final = build_matrix(
        tuple(tuple(_result(VISION_OPENAI, outcome) for outcome in attempt) for attempt in attempts),
        columns=("openai", "vertex_ai"),
        litellm_version="1.0.0",
        codex_version="0.1.0",
        generated_at=GENERATED_AT,
    )

    assert matrix.features[0].providers == {"openai": expected, "vertex_ai": NotTested()}


def test_every_setup_is_a_column_and_an_unknown_setup_is_kept() -> None:
    declared: Final = tuple(setup.id for setup in SETUPS)

    columns: Final = setup_columns((_result("a", Passed(), setup="zz_new_setup"), _result("b", Passed())))

    assert columns == (*declared, "zz_new_setup")


def test_rows_are_sorted_by_the_name_the_table_shows() -> None:
    results: Final = (
        CellResult(
            nodeid="a", row="real_model_name", row_name="Under the real model name", setup="openai", outcome=Passed()
        ),
        CellResult(nodeid="b", row="reasoning_effort", row_name="Reasoning effort", setup="openai", outcome=Passed()),
    )

    matrix: Final = build_matrix(
        (results,), columns=("openai",), litellm_version="1.0.0", codex_version="0.1.0", generated_at=GENERATED_AT
    )

    assert tuple(row.name for row in matrix.features) == ("Reasoning effort", "Under the real model name")


def test_cli_build_keeps_the_last_attempt_across_the_results_files_of_a_build(tmp_path: Path) -> None:
    first_run: Final = tmp_path / "attempt-0.jsonl"
    retry: Final = tmp_path / "attempt-1.jsonl"
    append_result(first_run, _result("vision[openai]", Failed(error="429")))
    append_result(first_run, _result("vision[vertex_ai]", Passed(), setup="vertex_ai"))
    append_result(retry, _result("vision[openai]", Passed()))
    out: Final = tmp_path / "matrix.json"

    built: Final = main(
        (
            "build",
            *("--results", str(first_run), str(retry), "--out", str(out)),
            *("--litellm-version", "1.2.3", "--codex-version", "0.166.0"),
        )
    )

    cells: Final = Matrix.model_validate_json(out.read_bytes()).features[0].providers
    assert built == 0
    assert (cells["openai"], cells["vertex_ai"]) == (Passed(first_attempt_error="429"), Passed())


def _results_file(path: Path, *revisions: str | None) -> Path:
    path.touch()
    for setup, revision in zip(("openai", "vertex_ai"), revisions, strict=False):
        append_result(
            path, _result(f"vision[{setup}]", Passed(), setup=setup).model_copy(update={"litellm_revision": revision})
        )
    return path


@pytest.mark.parametrize(
    ("first_run", "retry", "typed", "table_version"),
    (
        ((PUBLISHED_COMMIT,), (PUBLISHED_COMMIT,), None, PUBLISHED_COMMIT),
        ((PUBLISHED_COMMIT,), (PUBLISHED_COMMIT,), PUBLISHED_COMMIT, PUBLISHED_COMMIT),
        ((None,), (None,), "1.2.3", "1.2.3"),
        ((), (), "1.2.3", "1.2.3"),
    ),
)
def test_cli_build_names_the_litellm_commit_the_results_tested(
    tmp_path: Path,
    first_run: tuple[str | None, ...],
    retry: tuple[str | None, ...],
    typed: str | None,
    table_version: str,
) -> None:
    out: Final = tmp_path / "matrix.json"

    built: Final = main(
        (
            "build",
            *("--results", str(_results_file(tmp_path / "attempt-0.jsonl", *first_run))),
            str(_results_file(tmp_path / "attempt-1.jsonl", *retry)),
            *("--out", str(out), "--codex-version", "0.166.0"),
            *(("--litellm-version", typed) if typed is not None else ()),
        )
    )

    assert built == 0
    assert Matrix.model_validate_json(out.read_bytes()).litellm_version == table_version


@pytest.mark.parametrize(
    ("first_run", "retry", "typed", "refusal"),
    (
        (
            (PUBLISHED_COMMIT,),
            (PUBLISHED_COMMIT,),
            NEWER_COMMIT,
            f"The results tested LiteLLM {PUBLISHED_COMMIT}, not the {NEWER_COMMIT} that --litellm-version names",
        ),
        ((PUBLISHED_COMMIT,), (NEWER_COMMIT,), None, f"several LiteLLM commits ({PUBLISHED_COMMIT}, {NEWER_COMMIT})"),
        ((PUBLISHED_COMMIT,), (None,), PUBLISHED_COMMIT, f"several LiteLLM commits ({PUBLISHED_COMMIT}, none)"),
        ((PUBLISHED_COMMIT, None), (PUBLISHED_COMMIT,), None, f"several LiteLLM commits ({PUBLISHED_COMMIT}, none)"),
        ((None,), (None,), None, "The results name no LiteLLM commit"),
        ((), (), None, "The results name no LiteLLM commit"),
    ),
)
def test_cli_build_refuses_results_that_do_not_prove_one_litellm_commit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    first_run: tuple[str | None, ...],
    retry: tuple[str | None, ...],
    typed: str | None,
    refusal: str,
) -> None:
    out: Final = tmp_path / "matrix.json"

    built: Final = main(
        (
            "build",
            *("--results", str(_results_file(tmp_path / "attempt-0.jsonl", *first_run))),
            str(_results_file(tmp_path / "attempt-1.jsonl", *retry)),
            *("--out", str(out), "--codex-version", "0.166.0"),
            *(("--litellm-version", typed) if typed is not None else ()),
        )
    )

    assert built == BUILD_REFUSED_EXIT_CODE
    assert not out.exists()
    assert refusal in capsys.readouterr().err


def test_regressions_are_cells_that_were_green_and_are_not_anymore() -> None:
    old: Final = _matrix(
        MappingProxyType(
            {
                ("vision", "openai"): Passed(),
                ("vision", "vertex_ai"): Passed(),
                ("vision", "azure_openai"): Passed(),
                ("vision", "bedrock_runtime"): Passed(),
                ("vision", "bedrock_mantle"): Passed(),
                ("web_search", "openai"): Failed(error="old"),
                ("web_search", "vertex_ai"): NotTested(),
                ("web_search", "azure_openai"): KnownGap(reason="no route"),
                ("removed_row", "openai"): Passed(),
            }
        )
    )
    new: Final = _matrix(
        MappingProxyType(
            {
                ("vision", "openai"): Failed(error="no image"),
                ("vision", "vertex_ai"): KnownGap(reason="drops images"),
                ("vision", "azure_openai"): NotTested(reason="no credentials"),
                ("vision", "bedrock_runtime"): Passed(),
                ("web_search", "openai"): Failed(error="new"),
                ("web_search", "vertex_ai"): Failed(error="new"),
                ("web_search", "azure_openai"): Passed(),
                ("new_row", "openai"): Failed(error="new row"),
            }
        )
    )

    regressions: Final = find_regressions(old, new)

    assert frozenset((r.feature_id, r.provider, r.new_status, r.error) for r in regressions) == frozenset(
        (
            ("vision", "openai", "fail", "no image"),
            ("vision", "vertex_ai", "known_gap", "drops images"),
            ("vision", "azure_openai", "not_tested", "no credentials"),
            ("vision", "bedrock_mantle", "missing", ""),
            ("removed_row", "openai", "missing", ""),
        )
    )


def test_the_matrix_has_the_claude_code_matrix_shape() -> None:
    sample: Final = JSON_OBJECT.validate_json(CLAUDE_CODE_SAMPLE.read_bytes())
    matrix: Final = build_matrix(
        ((_result("a", Passed()), _result("b", Failed(error="boom"), setup="vertex_ai")),),
        columns=("openai", "vertex_ai"),
        litellm_version="1.0.0",
        codex_version="0.1.0",
        generated_at=GENERATED_AT,
    )

    built: Final = JSON_OBJECT.validate_json(matrix.model_dump_json(exclude_none=True))
    sample_row: Final = JSON_OBJECTS.validate_python(sample["features"])[0]
    built_row: Final = JSON_OBJECTS.validate_python(built["features"])[0]

    assert frozenset(built) == (frozenset(sample) - {"claude_code_version"}) | {"codex_version"}
    assert frozenset(built_row) == frozenset(sample_row)
    assert built_row["providers"] == {"openai": {"status": "pass"}, "vertex_ai": {"status": "fail", "error": "boom"}}


def test_cli_builds_the_matrix_and_fails_on_a_regression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    green_results: Final = tmp_path / "green.jsonl"
    red_results: Final = tmp_path / "red.jsonl"
    append_result(green_results, _result("a", Passed()))
    append_result(red_results, _result("a", Failed(error="no image")))
    green: Final = tmp_path / "green.json"
    red: Final = tmp_path / "red.json"

    built: Final = tuple(
        main(
            (
                "build",
                *("--results", str(results), "--out", str(out)),
                *("--litellm-version", "1.2.3", "--codex-version", "0.166.0"),
            )
        )
        for results, out in ((green_results, green), (red_results, red))
    )
    _ = capsys.readouterr()
    steady: Final = main(("regressions", "--old", str(green), "--new", str(green)))
    _ = capsys.readouterr()
    regressed: Final = main(("regressions", "--old", str(green), "--new", str(red)))

    assert built == (0, 0)
    red_matrix: Final = Matrix.model_validate_json(red.read_bytes())
    assert (red_matrix.litellm_version, red_matrix.codex_version) == ("1.2.3", "0.166.0")
    assert (steady, regressed) == (0, REGRESSION_EXIT_CODE)
    assert JSON_OBJECTS.validate_json(capsys.readouterr().out) == (
        {
            "feature_id": "vision",
            "feature_name": "Vision",
            "provider": "openai",
            "old_status": "pass",
            "new_status": "fail",
            "error": "no image",
        },
    )


def test_cli_refuses_a_baseline_table_that_does_not_exist(tmp_path: Path) -> None:
    new: Final = tmp_path / "new.json"
    _ = new.write_text(_matrix(MappingProxyType({("vision", "openai"): Passed()})).model_dump_json())

    with pytest.raises(ValidationError, match="old"):
        _ = main(("regressions", "--old", str(tmp_path / "missing.json"), "--new", str(new)))


def _only_newer_commits(older: str, newer: str) -> bool | None:
    if UNFETCHED_COMMIT in (older, newer):
        return None
    return (older, newer) in ((PUBLISHED_COMMIT, NEWER_COMMIT), (PUBLISHED_COMMIT, PUBLISHED_COMMIT))


def _merged_unless_a_branch(commit: str) -> bool | None:
    if commit == ORIGIN_DOWN_COMMIT:
        return None
    return commit != UNMERGED_COMMIT


def _publish(tmp_path: Path, published: Matrix, new: Matrix, *flags: str) -> tuple[int, Path]:
    published_path: Final = tmp_path / "published.json"
    new_path: Final = tmp_path / "new.json"
    _ = published_path.write_text(published.model_dump_json())
    _ = new_path.write_text(new.model_dump_json())
    published_code: Final = main(
        ("publish", "--new", str(new_path), "--published", str(published_path), *flags),
        _only_newer_commits,
        _merged_unless_a_branch,
    )
    return published_code, published_path


def test_publish_replaces_the_published_table_when_no_green_cell_turned_red(tmp_path: Path) -> None:
    newer: Final = _matrix(
        MappingProxyType({("vision", "openai"): Passed(), ("vision", "vertex_ai"): Passed()}),
        litellm_version=NEWER_COMMIT,
    )

    code, published = _publish(
        tmp_path, _matrix(MappingProxyType({("vision", "openai"): Failed(error="no image")})), newer
    )

    assert code == 0
    assert Matrix.model_validate_json(published.read_bytes()) == newer


def test_publish_refuses_a_table_that_turns_a_green_cell_red(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    green: Final = _matrix(MappingProxyType({("vision", "openai"): Passed()}))
    red: Final = _matrix(
        MappingProxyType({("vision", "openai"): Failed(error="no image")}), litellm_version=NEWER_COMMIT
    )

    code, published = _publish(tmp_path, green, red)

    assert code == REGRESSION_EXIT_CODE
    assert Matrix.model_validate_json(published.read_bytes()) == green
    assert [(r["provider"], r["new_status"]) for r in JSON_OBJECTS.validate_json(capsys.readouterr().out)] == [
        ("openai", "fail")
    ]


def test_publish_writes_an_accepted_regression_and_still_lists_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    red: Final = _matrix(
        MappingProxyType({("vision", "openai"): Failed(error="no image")}), litellm_version=NEWER_COMMIT
    )

    code, published = _publish(
        tmp_path, _matrix(MappingProxyType({("vision", "openai"): Passed()})), red, "--accept-regressions"
    )

    assert code == 0
    assert Matrix.model_validate_json(published.read_bytes()) == red
    assert [(r["provider"], r["new_status"]) for r in JSON_OBJECTS.validate_json(capsys.readouterr().out)] == [
        ("openai", "fail")
    ]


@pytest.mark.parametrize(
    ("new_commit", "refusal"),
    (
        (OLDER_COMMIT, f"which does not come after the published table's {PUBLISHED_COMMIT}"),
        (UNFETCHED_COMMIT, f"cannot tell whether LiteLLM {UNFETCHED_COMMIT} comes after {PUBLISHED_COMMIT}"),
    ),
)
def test_publish_refuses_a_table_whose_litellm_commit_does_not_come_after_the_published_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], new_commit: str, refusal: str
) -> None:
    published_table: Final = _matrix(MappingProxyType({("vision", "openai"): Failed(error="no image")}))
    newer_looking: Final = _matrix(MappingProxyType({("vision", "openai"): Passed()}), litellm_version=new_commit)

    code, published = _publish(tmp_path, published_table, newer_looking, "--accept-regressions")

    assert code == OUT_OF_ORDER_EXIT_CODE
    assert Matrix.model_validate_json(published.read_bytes()) == published_table
    assert refusal in capsys.readouterr().err


@pytest.mark.parametrize("published_version", ("unknown", "1.2.3"))
def test_publish_refuses_to_order_against_a_published_table_without_a_commit_sha(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], published_version: str
) -> None:
    published_table: Final = _matrix(
        MappingProxyType({("vision", "openai"): Failed(error="no image")}), litellm_version=published_version
    )

    code, published = _publish(
        tmp_path,
        published_table,
        _matrix(MappingProxyType({("vision", "openai"): Passed()}), litellm_version=NEWER_COMMIT),
    )

    assert code == OUT_OF_ORDER_EXIT_CODE
    assert Matrix.model_validate_json(published.read_bytes()) == published_table
    assert f"The published table names LiteLLM {published_version}, which is not a full commit SHA" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("new_commit", "refusal"),
    (
        (UNMERGED_COMMIT, "which is not on origin's default branch"),
        (ORIGIN_DOWN_COMMIT, f"cannot tell whether LiteLLM {ORIGIN_DOWN_COMMIT} is on origin's default branch"),
        ("unknown", "The new table names LiteLLM unknown, which is not a full commit SHA"),
        ("HEAD", "The new table names LiteLLM HEAD, which is not a full commit SHA"),
    ),
)
def test_publish_refuses_a_table_whose_litellm_commit_is_not_on_the_default_branch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], new_commit: str, refusal: str
) -> None:
    published_table: Final = _matrix(MappingProxyType({("vision", "openai"): Failed(error="no image")}))
    branch_table: Final = _matrix(MappingProxyType({("vision", "openai"): Passed()}), litellm_version=new_commit)

    code, published = _publish(tmp_path, published_table, branch_table, "--accept-regressions")

    assert code == UNMERGED_EXIT_CODE
    assert Matrix.model_validate_json(published.read_bytes()) == published_table
    assert refusal in capsys.readouterr().err


def test_publish_refuses_a_published_table_that_does_not_exist(tmp_path: Path) -> None:
    new: Final = tmp_path / "new.json"
    _ = new.write_text(_matrix(MappingProxyType({("vision", "openai"): Passed()})).model_dump_json())

    with pytest.raises(ValidationError, match="published"):
        _ = main(
            ("publish", "--new", str(new), "--published", str(tmp_path / "missing.json")),
            _only_newer_commits,
            _merged_unless_a_branch,
        )
    assert not (tmp_path / "missing.json").exists()


def _commit(repo: Path, message: str) -> str:
    _ = subprocess.run(
        ("git", "-C", str(repo), "commit", "--allow-empty", "--no-verify", "-q", "-m", message),
        check=True,
        env=GIT_IDENTITY,
    )
    head: Final = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "HEAD"), check=True, capture_output=True, text=True
    )
    return head.stdout.strip()


def test_git_says_whether_the_published_commit_comes_before_the_new_one(tmp_path: Path) -> None:
    _ = subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    first: Final = _commit(tmp_path, "first")
    second: Final = _commit(tmp_path, "second")

    answers: Final = tuple(
        git_is_ancestor(older, newer, repo=tmp_path)
        for older, newer in ((first, second), (second, second), (second, first), (first, "0" * 40))
    )

    assert answers == (True, True, False, None)


def _git(repo: Path, *args: str) -> None:
    _ = subprocess.run(("git", "-C", str(repo), *args), check=True, capture_output=True, env=GIT_IDENTITY)


def test_git_cannot_tell_the_order_in_a_shallow_clone(tmp_path: Path) -> None:
    origin: Final = tmp_path / "origin"
    _ = subprocess.run(("git", "init", "-q", str(origin)), check=True)
    first: Final = _commit(origin, "first")
    second: Final = _commit(origin, "second")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    shallow: Final = tmp_path / "shallow"
    _ = subprocess.run(("git", "clone", "-q", "--depth", "1", origin.as_uri(), str(shallow)), check=True)
    _git(shallow, "fetch", "-q", "--depth", "1", "origin", first)

    assert git_is_ancestor(first, second, repo=shallow) is None


def test_git_says_whether_a_commit_is_on_origins_default_branch(tmp_path: Path) -> None:
    origin: Final = tmp_path / "origin"
    _ = subprocess.run(("git", "init", "-q", "-b", "main", str(origin)), check=True)
    merged: Final = _commit(origin, "merged")
    clone: Final = tmp_path / "clone"
    _ = subprocess.run(("git", "clone", "-q", origin.as_uri(), str(clone)), check=True)
    _git(origin, "checkout", "-q", "-b", "feature")
    branch_only: Final = _commit(origin, "branch only")
    _git(origin, "checkout", "-q", "main")
    merged_after_the_clone: Final = _commit(origin, "merged after the clone")
    _git(clone, "fetch", "-q", "origin", "feature")
    no_origin: Final = tmp_path / "no-origin"
    _ = subprocess.run(("git", "init", "-q", str(no_origin)), check=True)

    answers: Final = tuple(
        git_is_merged(commit, repo=clone) for commit in (merged, merged_after_the_clone, branch_only)
    )

    assert answers == (True, True, False)
    assert git_is_merged(merged, repo=no_origin) is None


def test_git_reads_the_default_branch_from_origin_and_not_the_clones_saved_copy(tmp_path: Path) -> None:
    origin: Final = tmp_path / "origin"
    _ = subprocess.run(("git", "init", "-q", "-b", "main", str(origin)), check=True)
    _ = _commit(origin, "first")
    clone: Final = tmp_path / "clone"
    _ = subprocess.run(("git", "clone", "-q", origin.as_uri(), str(clone)), check=True)
    _git(origin, "checkout", "-q", "-b", "trunk")
    on_the_new_default: Final = _commit(origin, "on trunk")
    _git(origin, "checkout", "-q", "main")
    left_on_the_old_default: Final = _commit(origin, "left on main")
    _git(origin, "checkout", "-q", "trunk")
    _git(clone, "fetch", "-q", "origin", "main")

    answers: Final = tuple(
        git_is_merged(commit, repo=clone) for commit in (on_the_new_default, left_on_the_old_default)
    )

    assert answers == (True, False)
