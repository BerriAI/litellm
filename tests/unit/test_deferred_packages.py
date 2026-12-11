from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from litellm._deferred_packages import defer
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_PACKAGE: Final = "deferred_fixture_package"


@pytest.fixture
def package_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A package whose `__init__` counts its runs in `builtins` and re-exports `Light` from a submodule."""
    root: Final = tmp_path / _PACKAGE
    root.mkdir()
    (root / "light.py").write_text("class Light: ...\n")
    (root / "heavy.py").write_text("class Heavy: ...\n")
    (root / "about.py").write_text("__version__ = '1.2.3'\n")
    (root / "bound.py").write_text("from . import setting\nbound_setting = setting\n")
    (root / "__init__.py").write_text(
        "import builtins\n"
        "builtins.deferred_fixture_runs = getattr(builtins, 'deferred_fixture_runs', 0) + 1\n"
        "from .light import Light\n"
        "from .heavy import Heavy as Renamed\n"
        "from .about import __version__\n"
        "setting = 'default'\n"
        "from .bound import bound_setting\n"
        "__all__ = ['Light', 'Renamed', 'setting']\n"
        "for _name in __all__:\n"
        "    try:\n"
        "        globals()[_name].__module__ = __name__\n"
        "    except (TypeError, AttributeError):\n"
        "        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    importlib.invalidate_caches()
    defer(frozenset({_PACKAGE}))
    yield root
    for name in [name for name in sys.modules if name == _PACKAGE or name.startswith(f"{_PACKAGE}.")]:
        del sys.modules[name]
    import builtins

    vars(builtins).pop("deferred_fixture_runs", None)


def _init_runs() -> int:
    import builtins

    runs: Final[object] = vars(builtins).get("deferred_fixture_runs", 0)
    assert isinstance(runs, int)
    return runs


@pytest.mark.usefixtures("package_dir")
def test_importing_a_submodule_or_a_reexported_name_does_not_run_the_package_init() -> None:
    light: Final = importlib.import_module(f"{_PACKAGE}.light")
    package: Final = importlib.import_module(_PACKAGE)

    assert package.Light is light.Light
    assert package.Renamed is importlib.import_module(f"{_PACKAGE}.heavy").Heavy
    assert package.heavy.Heavy is package.Renamed
    assert _init_runs() == 0


@pytest.mark.usefixtures("package_dir")
def test_reading_a_name_only_the_init_defines_runs_the_init_once_and_keeps_reexported_identities() -> None:
    package: Final = importlib.import_module(_PACKAGE)
    light_before: Final[object] = package.Light

    assert package.setting == "default"
    assert package.setting == "default"
    assert _init_runs() == 1
    assert package.Light is light_before
    assert sorted(package.__all__) == ["Light", "Renamed", "setting"]


@pytest.mark.usefixtures("package_dir")
def test_assigning_a_package_attribute_before_the_init_ran_survives_the_init() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    package.setting = "mine"

    assert _init_runs() == 1
    assert package.setting == "mine"


@pytest.mark.usefixtures("package_dir")
def test_assigning_none_before_the_init_ran_survives_the_init() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    package.setting = None

    assert package.Light is importlib.import_module(f"{_PACKAGE}.light").Light
    assert package.bound_setting == "default"
    assert package.setting is None


@pytest.mark.usefixtures("package_dir")
def test_a_reexported_class_reports_the_module_the_init_would_give_it_before_and_after_the_init_runs() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    before: Final[object] = package.Light.__module__
    assert _init_runs() == 0
    _ = package.setting

    assert (before, package.Light.__module__, _init_runs()) == (_PACKAGE, _PACKAGE, 1)


@pytest.mark.usefixtures("package_dir")
def test_a_reexported_dunder_name_is_readable_without_running_the_init() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    assert package.__version__ == "1.2.3"
    assert _init_runs() == 0


@pytest.mark.usefixtures("package_dir")
def test_a_name_reexported_from_a_module_that_reads_the_package_runs_the_init() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    assert package.bound_setting == "default"
    assert package.setting == "default"


@pytest.mark.usefixtures("package_dir")
def test_a_missing_attribute_raises_attribute_error_like_a_plain_module() -> None:
    package: Final = importlib.import_module(_PACKAGE)

    assert not hasattr(package, "absent")
    assert not hasattr(package, "__absent__")
    assert "setting" in dir(package)


def test_an_init_that_fails_is_run_again_on_the_next_access(package_dir: Path) -> None:
    init: Final = package_dir / "__init__.py"
    working_source: Final = init.read_text()
    init.write_text("raise RuntimeError('init failed')\n")
    package: Final = importlib.import_module(_PACKAGE)

    with pytest.raises(RuntimeError, match="init failed"):
        _ = package.setting
    init.write_text(working_source)
    importlib.invalidate_caches()
    sys.modules.pop(f"{_PACKAGE}.light", None)

    assert package.setting == "default"


def _child(script: str, **extra_env: str) -> dict[str, object]:
    env: Final = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", **extra_env}
    if "LITELLM_DISABLE_LAZY_LOADING" not in extra_env:
        env.pop("LITELLM_DISABLE_LAZY_LOADING", None)
    result: Final = run_child_interpreter(script, env=env, timeout=120.0)
    assert result.returncode == 0, (
        f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    report: Final[dict[str, object]] = json.loads(result.stdout.strip().splitlines()[-1])
    return report


_COMPLETION: Final = (
    "response = litellm.completion(model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],"
    " mock_response='deferred')\n"
    "assert response.choices[0].message.content == 'deferred'\n"
)

_USE_OPENAI: Final = (
    "import json, sys\n"
    "openai_modules = sum(name.startswith('openai.') for name in sys.modules)\n"
    "import openai\n"
    "from openai.types.chat import ChatCompletion\n"
    "openai.api_key = 'assigned-before-first-read'\n"
    "client = openai.OpenAI(api_key='unused', base_url='http://127.0.0.1:9')\n"
    "try:\n"
    "    litellm.completion(model='gpt-4o-mini', messages=[], mock_response='litellm.RateLimitError')\n"
    "except openai.RateLimitError as error:\n"
    "    caught = type(error).__name__\n"
    "print(json.dumps({\n"
    "    'openai_modules': openai_modules,\n"
    "    'version': openai.__version__ == openai.version.VERSION,\n"
    "    'api_key': openai.api_key,\n"
    "    'client': type(client).__name__,\n"
    "    'async_client': openai.AsyncOpenAI.__name__,\n"
    "    'chat_completion': ChatCompletion is openai.types.chat.ChatCompletion,\n"
    "    'caught': caught,\n"
    "    'error_base': issubclass(litellm.BadRequestError, openai.BadRequestError),\n"
    "    'exports': 'OpenAI' in dir(openai) and 'OpenAI' in openai.__all__,\n"
    "}))\n"
)

_OPENAI_WORKS: Final = {
    "version": True,
    "api_key": "assigned-before-first-read",
    "client": "OpenAI",
    "async_client": "AsyncOpenAI",
    "chat_completion": True,
    "caught": "RateLimitError",
    "error_base": True,
    "exports": True,
}


def _openai_report(script: str, **extra_env: str) -> tuple[dict[str, object], int]:
    report: Final = _child(script + _COMPLETION + _USE_OPENAI, **extra_env)
    modules: Final = report.pop("openai_modules")
    assert isinstance(modules, int)
    return report, modules


def test_the_openai_sdk_works_in_user_code_after_a_completion_that_loaded_only_part_of_it() -> None:
    report, modules = _openai_report("import litellm\n")
    eager_report, eager_modules = _openai_report("import litellm\n", LITELLM_DISABLE_LAZY_LOADING="1")

    assert report == _OPENAI_WORKS
    assert eager_report == _OPENAI_WORKS
    assert modules < eager_modules * 0.6, (
        f"a completion loaded {modules} OpenAI SDK modules, against {eager_modules} with lazy loading disabled"
    )


def test_the_openai_sdk_works_when_user_code_imported_it_before_litellm() -> None:
    report, _ = _openai_report("import openai\nimport litellm\n")

    assert report == _OPENAI_WORKS
