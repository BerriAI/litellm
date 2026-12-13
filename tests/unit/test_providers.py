from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
from typing import Final

import pytest

from litellm import _providers
from litellm._providers import (
    PROVIDER_ATTRIBUTES,
    PROVIDER_INSTANCES,
    ProviderNotInstalledError,
    import_provider_module,
)
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter


@pytest.mark.parametrize("name", sorted(PROVIDER_ATTRIBUTES))
def test_every_registered_provider_attribute_resolves_to_the_object_at_its_location(name: str) -> None:
    module_path, attribute = PROVIDER_ATTRIBUTES[name]
    module: Final = importlib.import_module(module_path)
    expected: Final = (
        getattr(module, attribute)
        if hasattr(module, attribute)
        else importlib.import_module(f"{module_path}.{attribute}")
    )
    assert getattr(_providers, name) is expected


@pytest.mark.parametrize("name", sorted(PROVIDER_INSTANCES))
def test_a_provider_instance_is_built_once_from_its_registered_class(name: str) -> None:
    instance: Final = getattr(_providers, name)
    assert type(instance) is getattr(_providers, PROVIDER_INSTANCES[name])
    assert getattr(_providers, name) is instance


def test_an_unregistered_name_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="not_a_provider"):
        getattr(_providers, "not_a_provider")


def test_a_provider_whose_package_is_absent_raises_one_error_naming_the_extra_to_install() -> None:
    with pytest.raises(ProviderNotInstalledError) as raised:
        import_provider_module("litellm.llms.provider_that_was_not_installed.chat.transformation")
    assert raised.value.provider == "provider_that_was_not_installed"
    assert raised.value.name == "litellm.llms.provider_that_was_not_installed"
    assert "pip install 'litellm-core[provider_that_was_not_installed]'" in str(raised.value)
    assert isinstance(raised.value, ImportError)


def test_a_missing_third_party_dependency_of_an_installed_provider_is_not_reported_as_a_missing_provider() -> None:
    with pytest.raises(ModuleNotFoundError) as raised:
        import_provider_module("a_third_party_sdk_that_is_not_installed")
    assert not isinstance(raised.value, ProviderNotInstalledError)


def test_a_missing_module_inside_an_installed_provider_is_not_reported_as_a_missing_provider() -> None:
    with pytest.raises(ModuleNotFoundError) as raised:
        import_provider_module("litellm.llms.openai.module_that_does_not_exist")
    assert not isinstance(raised.value, ProviderNotInstalledError)


_UNINSTALLED_GROQ: Final = """
import importlib.abc, importlib.util, sys
absent = "litellm.llms.groq"

class Uninstalled(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == absent or fullname.startswith(absent + "."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)

sys.meta_path.insert(0, Uninstalled())
real_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, package=None: None if name == absent else real_find_spec(name, package)

import litellm
from litellm._provider_install import ProviderNotInstalledError

try:
    litellm.completion(
        model="groq/llama-3.3-70b-versatile", messages=[{"role": "user", "content": "hi"}], api_key="unused"
    )
except ProviderNotInstalledError as error:
    print("provider=" + error.provider)
"""


def test_completion_raises_the_missing_provider_error_when_the_resolved_provider_is_not_installed() -> None:
    result: Final = run_child_interpreter(
        _UNINSTALLED_GROQ, env={**os.environ, "LITELLM_LAZY_LOADING": "1"}, timeout=120.0
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "provider=groq"
