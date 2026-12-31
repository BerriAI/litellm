import fnmatch
import importlib.util
import itertools
import os
import re
import runpy
import sys
from contextvars import ContextVar
from importlib.machinery import ModuleSpec
from pathlib import Path, PurePosixPath
from typing import Final, cast

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import litellm
from litellm.proxy.lint_config import _GATEWAY_GENERAL_SETTINGS, format_finding, lint_file, main

VALID: Final = """\
model_list:
  - model_name: chat
    litellm_params:
      model: openai/gpt-5
      api_key: os.environ/OPENAI_API_KEY
      num_retries: 2
  - model_name: backup
    litellm_params:
      model: anthropic/claude-sonnet-4-5
      api_key: os.environ/ANTHROPIC_API_KEY
    model_info:
      max_output_tokens: 8192
litellm_settings:
  drop_params: true
  fallbacks: [{"chat": ["backup"]}]
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
router_settings:
  routing_strategy: simple-shuffle
"""
ENVIRON: Final = {"OPENAI_API_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-test", "LITELLM_MASTER_KEY": "sk-test"}
REPO: Final = Path(__file__).parents[3]


def _lint(tmp_path: Path, text: str, environ: dict[str, str] | None = None) -> list[str]:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    return [
        format_finding(Path("config.yaml"), finding)
        for finding in lint_file(config_path, ENVIRON if environ is None else environ)
    ]


def test_scim_id_mapping_has_no_findings(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID + "scim_settings:\n  attribute_mapping:\n    userName: user_id\n") == []


def test_valid_config_has_no_findings(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID) == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "model_name: backup",
            "model_nme: backup",
            [
                "config.yaml:7: error: model_list[1]: missing model_name",
                'config.yaml:7: warning: model_list[1].model_nme: unknown key, did you mean "model_name"?',
                'config.yaml:15: warning: litellm_settings.fallbacks[0]: model group "backup" is not in model_list',
            ],
        ),
        (
            "model: anthropic/claude-sonnet-4-5",
            "modle: anthropic/claude-sonnet-4-5",
            [
                "config.yaml:8: error: model_list[1].litellm_params: missing model",
                'config.yaml:9: warning: model_list[1].litellm_params.modle: unknown key, did you mean "model"?',
            ],
        ),
        (
            "drop_params: true",
            "drop_parms: true",
            ['config.yaml:14: warning: litellm_settings.drop_parms: unknown key, did you mean "drop_params"?'],
        ),
        (
            "general_settings:",
            "general_setings:",
            ['config.yaml:16: warning: general_setings: unknown key, did you mean "general_settings"?'],
        ),
        (
            "master_key: os.environ/LITELLM_MASTER_KEY",
            "master_kee: os.environ/LITELLM_MASTER_KEY",
            ['config.yaml:17: warning: general_settings.master_kee: unknown key, did you mean "master_key"?'],
        ),
        (
            '[{"chat": ["backup"]}]',
            '[{"chat": ["missing"]}]',
            ['config.yaml:15: warning: litellm_settings.fallbacks[0]: model group "missing" is not in model_list'],
        ),
        (
            "routing_strategy: simple-shuffle",
            "routing_strategy: simple-shufle",
            [
                "config.yaml:19: error: router_settings.routing_strategy: "
                'unknown strategy "simple-shufle", did you mean "simple-shuffle"?'
            ],
        ),
        (
            "  drop_params: true",
            "  drop_params: true\n  drop_params: false",
            ["config.yaml:15: error: litellm_settings.drop_params: duplicate key, only the last value is used"],
        ),
    ],
)
def test_one_mistake_is_reported_at_its_line(tmp_path: Path, old: str, new: str, expected: list[str]) -> None:
    assert old in VALID
    assert _lint(tmp_path, VALID.replace(old, new)) == expected


def test_malformed_yaml_is_one_error_with_a_line(tmp_path: Path) -> None:
    findings: Final = _lint(tmp_path, VALID.replace("litellm_settings:", "model_list: [\nlitellm_settings:"))
    assert len(findings) == 1
    assert findings[0].startswith("config.yaml:15: error: <root>: invalid YAML: "), findings[0]


def test_yaml_alias_that_contains_itself_is_linted_instead_of_crashing(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID + "loop: &loop [*loop]\n") == [
        "config.yaml:20: warning: loop[0]: YAML alias refers to itself, values inside it are not checked",
        "config.yaml:20: warning: loop: unknown key",
    ]


def test_alias_chain_deeper_than_the_recursion_limit_is_an_error_instead_of_a_crash(tmp_path: Path) -> None:
    depth: Final = sys.getrecursionlimit() + 100
    chain: Final = "".join(f"  A{index}: &a{index} [*a{index - 1}]\n" for index in range(1, depth))
    assert _lint(tmp_path, f"environment_variables:\n  A0: &a0 [x]\n{chain}") == [
        "config.yaml: error: <root>: config nests too deeply to check, through YAML aliases or indentation"
    ]


def test_alias_that_refers_to_itself_in_an_included_file_is_reported(tmp_path: Path) -> None:
    included: Final = tmp_path / "settings.yaml"
    included.write_text("environment_variables:\n  NESTED: &loop {inner: *loop}\n", encoding="utf-8")
    assert _lint(tmp_path, VALID + "include:\n  - settings.yaml\n") == [
        f"config.yaml:20: warning: include: {included}:2: environment_variables.NESTED.inner: "
        "YAML alias refers to itself, values inside it are not checked"
    ]


def _alias_bomb(levels: int) -> str:
    first: Final = f"  L0: &l0 [{', '.join('x' * 10)}]\n"
    rest: Final = "".join(f"  L{level}: &l{level} [{', '.join([f'*l{level - 1}'] * 10)}]\n" for level in range(1, levels))
    return f"environment_variables:\n{first}{rest}"


def test_alias_expansion_past_the_cap_is_an_error_instead_of_a_hang(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID + _alias_bomb(8)) == [
        "config.yaml: error: <root>: YAML aliases expand the config past 1,000,000 entries, so it is not checked"
    ]


def test_alias_expansion_past_the_cap_in_an_included_file_is_an_error_at_the_include_line(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text(_alias_bomb(8), encoding="utf-8")
    assert _lint(tmp_path, VALID + "include:\n  - settings.yaml\n") == [
        "config.yaml:20: error: include: YAML aliases expand the config past 1,000,000 entries, so it is not checked"
    ]


def test_includes_under_the_cap_one_by_one_but_over_it_together_are_an_error(tmp_path: Path) -> None:
    names: Final = tuple(f"settings{index}.yaml" for index in range(10))
    for name in names:
        (tmp_path / name).write_text(_alias_bomb(6), encoding="utf-8")
    assert _lint(tmp_path, VALID + "include:\n" + "".join(f"  - {name}\n" for name in names)) == [
        "config.yaml:20: error: include: YAML aliases expand the config past 1,000,000 entries, so it is not checked"
    ]


@pytest.mark.parametrize(
    ("included_text", "problem"),
    [
        ("master_key: [private-value-from-the-file\n", "{path}:2: invalid YAML (ParserError)"),
        ("master_key: *private-value-from-the-file\n", "{path}:1: invalid YAML (ComposerError)"),
        ("private-value-from-the-file\n", "{path}: must be a YAML mapping"),
    ],
)
def test_included_file_that_cannot_load_is_named_without_echoing_its_contents(
    tmp_path: Path, included_text: str, problem: str
) -> None:
    included: Final = tmp_path / "settings.yaml"
    included.write_text(included_text, encoding="utf-8")
    assert _lint(tmp_path, VALID + "include:\n  - settings.yaml\n") == [
        f"config.yaml:20: error: include: cannot load included config: {problem.format(path=included)}"
    ]


def test_unset_environment_variable_is_reported_unless_declared_in_config(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID, {"LITELLM_MASTER_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-test"}) == [
        "config.yaml:5: warning: model_list[0].litellm_params.api_key: environment variable OPENAI_API_KEY is not set"
    ]
    declared: Final = VALID + "environment_variables:\n  OPENAI_API_KEY: sk-test\n"
    assert _lint(tmp_path, declared, {"LITELLM_MASTER_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-test"}) == []


def test_fallback_to_model_defined_in_included_file_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "models.yaml").write_text(
        "model_list:\n  - model_name: included\n    litellm_params:\n      model: openai/gpt-5\n", encoding="utf-8"
    )
    text: Final = VALID.replace('["backup"]', '["included"]') + "include:\n  - models.yaml\n"
    assert _lint(tmp_path, text) == []


def test_non_mapping_root_is_an_error(tmp_path: Path) -> None:
    assert _lint(tmp_path, "- just\n- a list\n") == ["config.yaml: error: <root>: config must be a YAML mapping"]


@pytest.mark.parametrize(
    ("text", "flags", "exit_code"),
    [
        (VALID, [], 0),
        (VALID.replace("drop_params", "drop_parms"), [], 0),
        (VALID.replace("drop_params", "drop_parms"), ["--strict"], 1),
        (VALID.replace("simple-shuffle", "nope"), [], 1),
    ],
)
def test_exit_code_fails_on_errors_and_on_warnings_only_when_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, flags: list[str], exit_code: int
) -> None:
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    assert main([str(config_path), *flags]) == exit_code


def test_litellm_setting_under_general_settings_is_reported(tmp_path: Path) -> None:
    text: Final = VALID.replace("general_settings:\n", "general_settings:\n  drop_params: true\n")
    assert _lint(tmp_path, text) == [
        "config.yaml:17: warning: general_settings.drop_params: "
        "not read from general_settings, move it to litellm_settings"
    ]


def test_name_only_the_linter_itself_mentions_is_an_unknown_general_setting(tmp_path: Path) -> None:
    assert _lint(tmp_path, "general_settings:\n  openai_service_account_id: sa-123\n") == [
        "config.yaml:2: warning: general_settings.openai_service_account_id: unknown key"
    ]


def _rust_general_settings() -> frozenset[str]:
    settings: Final = REPO / "litellm/rust/crates/config/src/settings.rs"
    fields: Final = settings.read_text(encoding="utf-8").split("pub struct GeneralSettings {", 1)[1].split("\n}\n")[0]
    return frozenset(name for name in re.findall(r"pub (\w+):", fields) if name != "additional_fields")


def test_every_general_setting_the_rust_gateway_reads_is_known(tmp_path: Path) -> None:
    keys: Final = sorted(_rust_general_settings())
    assert len(keys) > 50
    findings: Final = _lint(tmp_path, "general_settings:\n" + "".join(f"  {key}: null\n" for key in keys))
    assert [finding for finding in findings if ": unexpected value: " not in finding] == []


def test_built_in_gateway_settings_are_all_still_read_by_the_rust_gateway() -> None:
    assert _GATEWAY_GENERAL_SETTINGS - _rust_general_settings() == frozenset()


def test_typo_of_a_gateway_only_general_setting_suggests_that_setting(tmp_path: Path) -> None:
    assert _lint(tmp_path, "general_settings:\n  database_statment_timeout: 5\n") == [
        'config.yaml:2: warning: general_settings.database_statment_timeout: unknown key, '
        'did you mean "database_statement_timeout"?'
    ]


def test_old_checkout_command_runs_the_same_linter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text("general_settings:\n  database_statment_timeout: 5\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["lint_config", "--strict", str(config_path)])
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("litellm.scripts.lint_config", run_name="__main__")
    old_command_output: Final = capsys.readouterr().out
    new_command_exit_code: Final = main(["--strict", str(config_path)])
    assert 'did you mean "database_statement_timeout"?' in old_command_output
    assert (exited.value.code, old_command_output) == (new_command_exit_code, capsys.readouterr().out)


_WHEEL_EXCLUDES_WHILE_LINTING: Final[ContextVar[tuple[str, ...]]] = ContextVar("wheel_excludes", default=())


class _ReadAFileTheWheelLeavesOut(Exception):
    pass


def _wheel_excludes() -> tuple[str, ...]:
    backend: Final = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["build-backend"]
    return (*backend.get("source-exclude", ()), *backend.get("wheel-exclude", ()))


def _left_out_of_the_wheel(path: Path, excludes: tuple[str, ...]) -> bool:
    if not path.is_relative_to(REPO):
        return False
    relative: Final = PurePosixPath(path.relative_to(REPO).as_posix())
    return any(
        fnmatch.fnmatchcase(str(candidate), glob)
        for candidate, glob in itertools.product((relative, *relative.parents), excludes)
    )


def _spec_locations(spec: object) -> tuple[str, ...]:
    if not isinstance(spec, ModuleSpec):
        return ()
    return (*((spec.origin,) if spec.origin else ()), *(spec.submodule_search_locations or ()))


def _imported_modules_the_wheel_leaves_out(excludes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        name
        for name, module in tuple(sys.modules.items())
        if any(
            _left_out_of_the_wheel(Path(where).resolve(), excludes)
            for where in _spec_locations(getattr(module, "__spec__", None))
        )
    )


def _refuse_data_files_the_wheel_leaves_out(event: str, args: tuple[object, ...]) -> None:
    excludes: Final = _WHEEL_EXCLUDES_WHILE_LINTING.get()
    opened: Final = args[0] if event == "open" and args else None
    if not excludes or not isinstance(opened, (str, bytes, os.PathLike)):
        return
    path: Final = Path(os.fsdecode(opened)).resolve()
    if path.suffix not in (".py", ".pyc") and _left_out_of_the_wheel(path, excludes):
        raise _ReadAFileTheWheelLeavesOut(path)


sys.addaudithook(_refuse_data_files_the_wheel_leaves_out)


def test_the_linter_and_every_file_it_reads_or_imports_ship_in_the_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excludes: Final = _wheel_excludes()
    shipped: Final = importlib.util.find_spec("litellm.proxy.lint_config")
    assert shipped is not None and shipped.origin is not None
    assert not _left_out_of_the_wheel(Path(shipped.origin).resolve(), excludes)
    spec: Final = importlib.util.spec_from_file_location("lint_config_with_empty_caches", shipped.origin)
    assert spec is not None and spec.loader is not None
    fresh_linter: Final = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh_linter)
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        "litellm_settings:\n  drop_paramz: true\ngeneral_settings:\n  database_statment_timeout: 5\n",
        encoding="utf-8",
    )
    for name in _imported_modules_the_wheel_leaves_out(excludes):
        monkeypatch.delitem(sys.modules, name)
    token: Final = _WHEEL_EXCLUDES_WHILE_LINTING.set(excludes)
    try:
        spec.loader.exec_module(fresh_linter)
        findings: Final = [
            fresh_linter.format_finding(Path("config.yaml"), finding)
            for finding in fresh_linter.lint_file(config_path, ENVIRON)
        ]
    finally:
        _WHEEL_EXCLUDES_WHILE_LINTING.reset(token)
    assert _imported_modules_the_wheel_leaves_out(excludes) == ()
    assert findings == [
        'config.yaml:2: warning: litellm_settings.drop_paramz: unknown key, did you mean "drop_params"?',
        "config.yaml:4: warning: general_settings.database_statment_timeout: unknown key, "
        'did you mean "database_statement_timeout"?',
    ]


def test_fallback_targets_that_are_not_a_list_are_an_error(tmp_path: Path) -> None:
    assert _lint(tmp_path, VALID.replace('["backup"]', "backup")) == [
        'config.yaml:15: error: litellm_settings.fallbacks[0]: fallbacks for "chat" must be a list of model groups, '
        "like {chat: [backup]}"
    ]


def test_mistake_in_included_file_is_reported_at_the_include_line(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("router_settings:\n  num_retrys: 2\n", encoding="utf-8")
    text: Final = VALID.replace(
        "router_settings:\n  routing_strategy: simple-shuffle\n", "include:\n  - settings.yaml\n"
    )
    assert _lint(tmp_path, text) == [
        'config.yaml:18: warning: router_settings.num_retrys: unknown key, did you mean "num_retries"? '
        "(in an included file)"
    ]


def test_duplicate_key_in_included_file_is_reported_beside_its_other_mistakes(tmp_path: Path) -> None:
    included: Final = tmp_path / "settings.yaml"
    included.write_text(
        "litellm_settings:\n  set_verbose: true\n  set_verbose: false\n  drop_parms: true\n", encoding="utf-8"
    )
    assert _lint(tmp_path, VALID + "include:\n  - settings.yaml\n") == [
        f"config.yaml:20: error: include: {included}:3: litellm_settings.set_verbose: duplicate key, "
        "only the last value is used",
        'config.yaml:20: warning: litellm_settings.drop_parms: unknown key, did you mean "drop_params"? '
        "(in an included file)",
    ]


def test_missing_included_file_still_reports_the_root_files_duplicate_keys(tmp_path: Path) -> None:
    text: Final = "general_settings: {}\ngeneral_settings: {}\ninclude:\n  - missing.yaml\n"
    findings: Final = _lint(tmp_path, text)
    assert len(findings) == 2
    assert findings[0] == "config.yaml:2: error: general_settings: duplicate key, only the last value is used"
    assert findings[1].startswith("config.yaml:3: error: include: cannot load included config: "), findings[1]


def test_fallback_shape_is_checked_when_models_live_in_the_db(tmp_path: Path) -> None:
    text: Final = "litellm_settings:\n  fallbacks: chat\n  default_fallbacks: backup\n"
    assert _lint(tmp_path, text) == [
        "config.yaml:2: error: litellm_settings.fallbacks: must be a list like [{model_group: [fallback_group]}]",
        "config.yaml:3: error: litellm_settings.default_fallbacks: must be a list of model groups like [fallback_group]",
    ]


def test_fallbacks_to_db_models_are_not_reported_without_a_model_list(tmp_path: Path) -> None:
    text: Final = "router_settings:\n  fallbacks: [{chat: [backup]}]\n  default_fallbacks: [backup]\n"
    assert _lint(tmp_path, text) == []


def test_null_fallback_settings_are_treated_as_unset(tmp_path: Path) -> None:
    text: Final = "router_settings:\n  fallbacks: null\n  context_window_fallbacks:\n  default_fallbacks: null\n"
    assert _lint(tmp_path, text) == []


def test_mistake_in_included_section_that_replaces_a_root_section_is_attributed_to_the_include(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("router_settings:\n  routing_strategy: simple-shufle\n", encoding="utf-8")
    assert _lint(tmp_path, VALID + "include:\n  - settings.yaml\n") == [
        'config.yaml:20: error: router_settings.routing_strategy: unknown strategy "simple-shufle", '
        'did you mean "simple-shuffle"? (in an included file)'
    ]


def test_included_model_list_that_is_not_a_list_is_attributed_to_the_include(tmp_path: Path) -> None:
    (tmp_path / "models.yaml").write_text("model_list:\n  model_name: extra\n", encoding="utf-8")
    assert _lint(
        tmp_path, VALID.replace('  fallbacks: [{"chat": ["backup"]}]\n', "") + "include:\n  - models.yaml\n"
    ) == ["config.yaml:19: error: model_list: must be a list of model entries (in an included file)"]


def _model_entry(litellm_params: str, model_info: str = "") -> str:
    return f"model_list:\n  - model_name: chat\n    litellm_params: {litellm_params}\n" + (
        f"    model_info: {model_info}\n" if model_info else ""
    )


@pytest.mark.parametrize(
    ("model_info", "expected"),
    [
        (
            "{max_output_tokns: 100}",
            [
                'config.yaml:4: warning: model_list[0].model_info.max_output_tokns: unknown key, did you mean "max_output_tokens"?'
            ],
        ),
        (
            "{input_cost_per_token: abc}",
            [
                "config.yaml:4: warning: model_list[0].model_info.input_cost_per_token: "
                "unexpected value: Input should be a valid number, unable to parse string as a number"
            ],
        ),
        (
            "{max_output_tokens: lots}",
            [
                "config.yaml:4: warning: model_list[0].model_info.max_output_tokens: "
                "unexpected value: expected a number, got 'lots'"
            ],
        ),
        (
            "{cache_creation_input_token_cost_above_1hr: -1}",
            [
                "config.yaml:4: warning: model_list[0].model_info.cache_creation_input_token_cost_above_1hr: "
                "unexpected value: must not be negative, got -1"
            ],
        ),
        (
            '{input_cost_per_token: "-1"}',
            [
                "config.yaml:4: warning: model_list[0].model_info.input_cost_per_token: "
                "unexpected value: must not be negative, got '-1'"
            ],
        ),
        ("{max_output_tokens: 1" + "0" * 400 + "}", []),
        (
            "{input_cost_per_token: .nan}",
            [
                "config.yaml:4: warning: model_list[0].model_info.input_cost_per_token: "
                "unexpected value: must be a finite number, got nan"
            ],
        ),
        (
            "{output_cost_per_token: .inf}",
            [
                "config.yaml:4: warning: model_list[0].model_info.output_cost_per_token: "
                "unexpected value: must be a finite number, got inf"
            ],
        ),
        (
            "{supports_vision: null}",
            [
                "config.yaml:4: warning: model_list[0].model_info.supports_vision: "
                "unexpected value: expected true or false, got null, remove the key to leave it unset"
            ],
        ),
        (
            '{supports_vision: "false"}',
            [
                "config.yaml:4: warning: model_list[0].model_info.supports_vision: "
                "unexpected value: expected true or false, got 'false'"
            ],
        ),
        (
            "{supports_function_calling: 1}",
            [
                "config.yaml:4: warning: model_list[0].model_info.supports_function_calling: "
                "unexpected value: expected true or false, got 1"
            ],
        ),
        (
            "{supports_vision: false, supports_function_calling: true, supports_pdf_input: os.environ/OPENAI_API_KEY}",
            [],
        ),
        ("[max_output_tokens]", ["config.yaml:4: error: model_list[0].model_info: must be a mapping"]),
        ("{my_team_label: blue, max_output_tokens: 100, input_cost_per_token: os.environ/OPENAI_API_KEY}", []),
    ],
)
def test_model_info_mistake_is_reported(tmp_path: Path, model_info: str, expected: list[str]) -> None:
    assert _lint(tmp_path, _model_entry("{model: openai/gpt-5, api_key: sk-test}", model_info)) == expected


@pytest.mark.parametrize(
    ("model_info", "expected"),
    [
        (
            "",
            [
                "config.yaml:2: warning: model_list[0]: azure/my-deployment is not in LiteLLM's model cost map, "
                "so cost tracking and token limits need model_info.base_model or model_info.input_cost_per_token, "
                "model_info.output_cost_per_token, model_info.max_input_tokens, model_info.max_output_tokens"
            ],
        ),
        (
            "{input_cost_per_token: 0.1, max_input_tokens: 1000}",
            [
                "config.yaml:4: warning: model_list[0].model_info: azure/my-deployment is not in LiteLLM's model cost "
                "map, so cost tracking and token limits need model_info.base_model or "
                "model_info.output_cost_per_token, model_info.max_output_tokens"
            ],
        ),
        ("{base_model: azure/gpt-4o}", []),
        (
            "{input_cost_per_token: 0.1, output_cost_per_token: 0.2, max_input_tokens: 1000, max_output_tokens: 100}",
            [],
        ),
    ],
)
def test_model_missing_from_cost_map_needs_its_price_and_limits(
    tmp_path: Path, model_info: str, expected: list[str]
) -> None:
    params: Final = "{model: azure/my-deployment, api_key: k, api_base: https://example.com, api_version: v}"
    assert _lint(tmp_path, _model_entry(params, model_info)) == expected


def test_prices_under_litellm_params_count_for_a_model_missing_from_the_cost_map(tmp_path: Path) -> None:
    params: Final = (
        "{model: azure/my-deployment, api_key: k, api_base: https://example.com, api_version: v, "
        "input_cost_per_token: 0.1, output_cost_per_token: 0.2}"
    )
    assert _lint(tmp_path, _model_entry(params, "{max_input_tokens: 1000, max_output_tokens: 100}")) == []


def test_token_limits_under_litellm_params_do_not_count_for_a_model_missing_from_the_cost_map(tmp_path: Path) -> None:
    params: Final = (
        "{model: azure/my-deployment, api_key: k, api_base: https://example.com, api_version: v, "
        "max_input_tokens: 1000, max_output_tokens: 100}"
    )
    assert _lint(tmp_path, _model_entry(params, "{input_cost_per_token: 0.1, output_cost_per_token: 0.2}")) == [
        "config.yaml:4: warning: model_list[0].model_info: azure/my-deployment is not in LiteLLM's model cost map, "
        "so cost tracking and token limits need model_info.base_model or "
        "model_info.max_input_tokens, model_info.max_output_tokens"
    ]


def test_wildcard_model_is_not_checked_against_the_cost_map(tmp_path: Path) -> None:
    assert _lint(tmp_path, _model_entry('{model: "openai/*"}')) == []


@pytest.mark.parametrize(
    ("litellm_params", "environ", "expected"),
    [
        (
            "{model: vertex_ai/gemini-2.5-pro, vertex_project: demo}",
            {},
            [
                "config.yaml:3: warning: model_list[0].litellm_params: vertex_ai/gemini-2.5-pro needs "
                "VERTEXAI_LOCATION in the environment or litellm_params.vertex_location"
            ],
        ),
        ("{model: vertex_ai/gemini-2.5-pro, vertex_project: demo, vertex_location: us-central1}", {}, []),
        (
            "{model: vertex_ai/gemini-2.5-pro}",
            {"VERTEXAI_PROJECT": "demo", "VERTEXAI_LOCATION": "us-central1"},
            [],
        ),
        (
            "{model: azure/gpt-4o, api_base: https://example.com, api_version: v}",
            {},
            [
                "config.yaml:3: warning: model_list[0].litellm_params: azure/gpt-4o needs "
                "AZURE_API_KEY in the environment or litellm_params.api_key"
            ],
        ),
        ("{model: azure/gpt-4o, api_base: https://example.com, api_version: v, azure_ad_token: t}", {}, []),
        (
            "{model: bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0, aws_access_key_id: id}",
            {},
            [
                "config.yaml:3: warning: model_list[0].litellm_params: "
                "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0 needs "
                "AWS_SECRET_ACCESS_KEY in the environment or litellm_params.aws_secret_access_key"
            ],
        ),
        ("{model: bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0, aws_role_name: role}", {}, []),
        (
            "{model: bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0, aws_session_token: t}",
            {},
            [
                "config.yaml:3: warning: model_list[0].litellm_params: "
                "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0 needs "
                "AWS_ACCESS_KEY_ID in the environment or litellm_params.aws_access_key_id",
                "config.yaml:3: warning: model_list[0].litellm_params: "
                "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0 needs "
                "AWS_SECRET_ACCESS_KEY in the environment or litellm_params.aws_secret_access_key",
            ],
        ),
        ("{model: vertex_ai/gemini-2.5-pro, vertex_location: us-central1}", {"VERTEXAI_PROJECT": "demo"}, []),
    ],
)
def test_provider_setting_missing_from_params_and_environment_is_reported(
    tmp_path: Path, litellm_params: str, environ: dict[str, str], expected: list[str]
) -> None:
    assert _lint(tmp_path, _model_entry(litellm_params), environ) == expected


def test_provider_key_declared_under_environment_variables_is_accepted(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: openai/gpt-5}") + "environment_variables:\n  OPENAI_API_KEY: sk-test\n"
    assert _lint(tmp_path, text, {}) == []


@pytest.mark.parametrize(
    ("litellm_params", "expected"),
    [
        (
            "{model: gpt-4o, custom_llm_provider: azure, api_base: https://example.com, api_version: v}",
            [
                "config.yaml:3: warning: model_list[0].litellm_params: azure/gpt-4o needs "
                "AZURE_API_KEY in the environment or litellm_params.api_key"
            ],
        ),
        ("{model: azure/gpt-4o, litellm_credential_name: shared}", []),
        (
            "{model: azure/gpt-4o, api_base: https://example.com, api_version: v, "
            "tenant_id: t, client_id: c, client_secret: s}",
            [],
        ),
    ],
)
def test_provider_field_and_stored_credentials_decide_what_a_model_needs(
    tmp_path: Path, litellm_params: str, expected: list[str]
) -> None:
    assert _lint(tmp_path, _model_entry(litellm_params), {}) == expected


def test_azure_client_secret_needs_its_tenant_and_client_from_settings_or_the_environment(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: azure/gpt-4o, api_base: https://example.com, api_version: v, client_secret: s}")
    assert _lint(tmp_path, text, {"AZURE_TENANT_ID": "t", "AZURE_CLIENT_ID": "c"}) == []
    assert _lint(tmp_path, text, {"AZURE_TENANT_ID": "t"}) == [
        "config.yaml:3: warning: model_list[0].litellm_params: azure/gpt-4o needs "
        "AZURE_API_KEY in the environment or litellm_params.api_key"
    ]


def test_declared_environment_variable_can_reference_an_earlier_declared_one(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: openai/gpt-5}") + (
        "environment_variables:\n  SHARED_KEY: sk-test\n  OPENAI_API_KEY: os.environ/SHARED_KEY\n"
    )
    assert _lint(tmp_path, text, {}) == []


def test_declared_environment_variable_wins_over_the_process_environment(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: openai/gpt-5}") + "environment_variables:\n  OPENAI_API_KEY: sk-test\n"
    assert _lint(tmp_path, text, {"OPENAI_API_KEY": ""}) == []


def test_provider_key_value_declared_under_environment_variables_is_used(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: gnani/prisma-v2.5}") + "environment_variables:\n  GNANI_API_KEY: test\n"
    assert _lint(tmp_path, text, {}) == []


@pytest.mark.parametrize("model", ["chatgpt/gpt-5", "github_copilot/gpt-4"])
def test_linting_never_resolves_a_provider_that_logs_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("lint resolved a provider that starts a login")

    monkeypatch.setattr("litellm.utils.litellm_utils.get_llm_provider", fail)
    full: Final = "{input_cost_per_token: 0, output_cost_per_token: 0, max_input_tokens: 1, max_output_tokens: 1}"
    assert _lint(tmp_path, _model_entry(f"{{model: {model}}}", full), {}) == []


def test_linting_leaves_the_process_environment_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LINT_CONFIG_SENTINEL", "kept")
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    _lint(tmp_path, VALID)
    assert os.environ["LINT_CONFIG_SENTINEL"] == "kept"
    assert "LITELLM_MASTER_KEY" not in os.environ


def test_declared_environment_variable_pointing_at_an_unset_one_stays_unset(
    tmp_path: Path,
) -> None:
    text: Final = _model_entry("{model: openai/gpt-5}") + (
        "environment_variables:\n  OPENAI_API_KEY: os.environ/LATER_KEY\n  LATER_KEY: sk-test\n"
    )
    needs: Final = [
        "config.yaml:3: warning: model_list[0].litellm_params: openai/gpt-5 needs "
        "OPENAI_API_KEY in the environment or litellm_params.api_key"
    ]
    assert _lint(tmp_path, text, {}) == needs
    assert _lint(tmp_path, text, {"OPENAI_API_KEY": "sk-process"}) == []


_OPUS_MAP_ENTRY: Final = {
    "litellm_provider": "anthropic",
    "mode": "chat",
    "max_input_tokens": 200000,
    "max_output_tokens": 64000,
    "input_cost_per_token": 5e-06,
    "output_cost_per_token": 2.5e-05,
    "cache_creation_input_token_cost": 6.25e-06,
    "cache_creation_input_token_cost_above_1hr": 1e-05,
    "cache_read_input_token_cost": 5e-07,
    "input_cost_per_token_above_200k_tokens": 1e-05,
    "search_context_cost_per_query": {"search_context_size_low": 0.01},
    "output_cost_per_reasoning_token": None,
}
_GPT_MAP_ENTRY: Final = {
    "litellm_provider": "openai",
    "mode": "chat",
    "max_input_tokens": 128000,
    "max_output_tokens": 16384,
    "input_cost_per_token": 2.5e-06,
    "output_cost_per_token": 1e-05,
    "cache_read_input_token_cost": 1.25e-06,
    "regional_processing_uplift_multiplier_eu": 1.1,
    "fedramp_uplift_multiplier": 1.1,
}
_OPUS_PRICES: Final = (
    "{input_cost_per_token: 1, output_cost_per_token: 1, cache_creation_input_token_cost: 1, "
    "cache_read_input_token_cost: 1, input_cost_per_token_above_200k_tokens: 1, "
    "search_context_cost_per_query: {search_context_size_low: 1}}"
)
_GPT_PRICES: Final = (
    "{input_cost_per_token: 1, output_cost_per_token: 1, cache_read_input_token_cost: 1, "
    "regional_processing_uplift_multiplier_eu: 1, fedramp_uplift_multiplier: 1}"
)
_OPUS_NEEDS_1HR: Final = [
    "config.yaml:4: error: model_list[0].model_info: anthropic/lint-opus would take these prices from "
    "LiteLLM's model cost map, set them in model_info: cache_creation_input_token_cost_above_1hr"
]


@pytest.fixture
def price_map(monkeypatch: pytest.MonkeyPatch) -> None:
    model_cost: Final = cast("dict[str, object]", litellm.model_cost)  # pyright: ignore[reportUnknownMemberType]  # litellm.model_cost is an untyped dict
    monkeypatch.setitem(model_cost, "lint-opus", _OPUS_MAP_ENTRY)
    monkeypatch.setitem(model_cost, "lint-gpt", _GPT_MAP_ENTRY)


def _lint_prices(tmp_path: Path, text: str, *, require_explicit_prices: bool = True) -> list[str]:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    return [
        format_finding(Path("config.yaml"), finding)
        for finding in lint_file(config_path, ENVIRON, require_explicit_prices=require_explicit_prices)
    ]


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_flags_a_price_the_cost_map_has_for_the_model(tmp_path: Path) -> None:
    text: Final = _model_entry("{model: anthropic/lint-opus}", _OPUS_PRICES)
    assert _lint_prices(tmp_path, text) == _OPUS_NEEDS_1HR
    assert _lint_prices(tmp_path, text, require_explicit_prices=False) == []
    assert _lint(tmp_path, text) == []


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_passes_once_every_mapped_price_is_set(tmp_path: Path) -> None:
    complete: Final = _OPUS_PRICES.replace("{input", "{cache_creation_input_token_cost_above_1hr: 1, input", 1)
    assert _lint_prices(tmp_path, _model_entry("{model: anthropic/lint-opus}", complete)) == []
    in_params: Final = "{model: anthropic/lint-opus, cache_creation_input_token_cost_above_1hr: 1}"
    assert _lint_prices(tmp_path, _model_entry(in_params, _OPUS_PRICES)) == []


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_only_asks_for_prices_in_that_models_map_entry(tmp_path: Path) -> None:
    assert _lint_prices(tmp_path, _model_entry("{model: openai/lint-gpt}", _GPT_PRICES)) == []


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_asks_for_billing_multipliers(tmp_path: Path) -> None:
    info: Final = "{input_cost_per_token: 1, output_cost_per_token: 1, cache_read_input_token_cost: 1}"
    assert _lint_prices(tmp_path, _model_entry("{model: openai/lint-gpt}", info)) == [
        "config.yaml:4: error: model_list[0].model_info: openai/lint-gpt would take these prices from LiteLLM's "
        "model cost map, set them in model_info: fedramp_uplift_multiplier, regional_processing_uplift_multiplier_eu"
    ]


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_uses_base_model_and_counts_a_null_price_as_unset(tmp_path: Path) -> None:
    info: Final = _OPUS_PRICES.replace(
        "{input", "{base_model: anthropic/lint-opus, cache_creation_input_token_cost_above_1hr: null, input", 1
    )
    params: Final = "{model: azure/my-deployment, api_base: https://example.com, api_version: v, api_key: k}"
    assert _lint_prices(tmp_path, _model_entry(params, info)) == _OPUS_NEEDS_1HR


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_lists_every_missing_price_when_model_info_is_absent(tmp_path: Path) -> None:
    assert _lint_prices(tmp_path, _model_entry("{model: openai/lint-gpt}")) == [
        "config.yaml:2: error: model_list[0]: openai/lint-gpt would take these prices from LiteLLM's model cost map, "
        "set them in model_info: cache_read_input_token_cost, fedramp_uplift_multiplier, input_cost_per_token, "
        "output_cost_per_token, regional_processing_uplift_multiplier_eu"
    ]


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_ignores_a_price_litellm_params_does_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_GPT_MAP_ENTRY, "input_cost_per_request", 0.01)
    params: Final = "{model: openai/lint-gpt, input_cost_per_request: 1}"
    assert _lint_prices(tmp_path, _model_entry(params, _GPT_PRICES)) == [
        "config.yaml:3: warning: model_list[0].litellm_params.input_cost_per_request: unknown key, did you mean "
        '"input_cost_per_query"?',
        "config.yaml:4: error: model_list[0].model_info: openai/lint-gpt would take these prices from LiteLLM's "
        "model cost map, set them in model_info: input_cost_per_request",
    ]


def test_require_explicit_prices_skips_wildcard_and_unmapped_models(tmp_path: Path) -> None:
    assert _lint_prices(tmp_path, _model_entry("{model: openai/*}")) == []
    unmapped: Final = _lint_prices(tmp_path, _model_entry("{model: openai/my-own-model}"))
    assert [line.split(": ")[1] for line in unmapped] == ["warning"]


@pytest.mark.usefixtures("price_map")
def test_require_explicit_prices_flag_alone_makes_the_exit_code_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(_model_entry("{model: anthropic/lint-opus}", _OPUS_PRICES), encoding="utf-8")
    assert main([str(config_path)]) == 0
    assert main([str(config_path), "--require-explicit-prices"]) == 1


def test_a_model_that_only_matches_a_family_default_is_reported_as_unmapped(tmp_path: Path) -> None:
    assert _lint(tmp_path, _model_entry("{model: anthropic/claude-opus-9}")) == [
        "config.yaml:2: warning: model_list[0]: anthropic/claude-opus-9 is not in LiteLLM's model cost map, "
        "so cost tracking and token limits need model_info.base_model or model_info.input_cost_per_token, "
        "model_info.output_cost_per_token, model_info.max_input_tokens, model_info.max_output_tokens"
    ]


@pytest.mark.parametrize(
    ("model", "alternate", "documented"),
    [
        ("cohere/command-r", "CO_API_KEY", "COHERE_API_KEY"),
        ("featherless_ai/lint-model", "FEATHERLESS_API_KEY", "FEATHERLESS_AI_API_KEY"),
        ("perplexity/sonar", "PERPLEXITY_API_KEY", "PERPLEXITYAI_API_KEY"),
        ("replicate/meta/lint-model", "REPLICATE_API_TOKEN", "REPLICATE_API_KEY"),
        ("volcengine/lint-model", "ARK_API_KEY", "VOLCENGINE_API_KEY"),
    ],
)
def test_a_provider_key_under_its_alternate_environment_name_is_not_reported_missing(
    tmp_path: Path, model: str, alternate: str, documented: str
) -> None:
    text: Final = _model_entry(f"{{model: {model}}}", "{base_model: gpt-4o}")
    needs_key: Final = (
        f"config.yaml:3: warning: model_list[0].litellm_params: {model} needs {documented} in the environment"
    )
    assert [
        [line.partition(" or ")[0] for line in _lint(tmp_path, text, environ)]
        for environ in ({}, {alternate: "sk-test"})
    ] == [[needs_key], []]


def test_openai_workload_identity_counts_as_authentication_only_when_complete(tmp_path: Path) -> None:
    needs_key: Final = (
        "config.yaml:3: warning: model_list[0].litellm_params: openai/gpt-4o needs OPENAI_API_KEY "
        "in the environment or litellm_params.api_key"
    )
    token_file: Final = ", openai_identity_token_file: /var/run/token"
    ids: Final = ", openai_identity_provider_id: idp_1, openai_service_account_id: sa_1"
    assert [
        _lint(tmp_path, _model_entry(f"{{model: openai/gpt-4o{extra}}}"), environ)
        for extra, environ in (
            ("", {}),
            (token_file, {}),
            (token_file + ids, {}),
            (token_file, {"OPENAI_IDENTITY_PROVIDER_ID": "idp_1", "OPENAI_SERVICE_ACCOUNT_ID": "sa_1"}),
        )
    ] == [[needs_key], [needs_key], [], []]


def test_an_empty_declared_environment_variable_does_not_count_as_set(tmp_path: Path) -> None:
    text: Final = "environment_variables:\n  OPENAI_API_KEY:\n" + _model_entry("{model: openai/gpt-4o}")
    assert _lint(tmp_path, text, {"OPENAI_API_KEY": "sk-test"}) == [
        "config.yaml:5: warning: model_list[0].litellm_params: openai/gpt-4o needs OPENAI_API_KEY "
        "in the environment or litellm_params.api_key"
    ]


def test_an_api_key_param_satisfies_a_provider_whose_environment_name_is_a_token(tmp_path: Path) -> None:
    assert [
        [
            line.partition(" needs ")[2]
            for line in _lint(
                tmp_path, _model_entry(f"{{model: datarobot/lint-model{extra}}}", "{base_model: gpt-4o}"), {}
            )
        ]
        for extra in ("", ", api_key: sk-test")
    ] == [["DATAROBOT_API_TOKEN in the environment"], []]
