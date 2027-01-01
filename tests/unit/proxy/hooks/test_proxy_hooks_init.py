"""Regression guard for the enterprise hook registration / import cycle.

Python 3.13 is stricter about partially-initialized modules and surfaces
cycles that Python 3.12 silently tolerated. The previous bug:

  litellm.proxy.hooks.__init__
    -> litellm.enterprise.enterprise_hooks
    -> litellm_enterprise.proxy.hooks.managed_files
    -> litellm.llms.base_llm.managed_resources.isolation
    -> litellm.proxy.management_endpoints.common_utils
    -> litellm.proxy.utils  (re-enters litellm.proxy.hooks mid-init)

silently swallowed the ImportError in `hooks/__init__.py`, leaving
``managed_files`` unregistered and the /files endpoint returning 500.

The PyPI wheel excludes ``litellm/enterprise``, so the same ImportError also
fires on ``pip install 'litellm[proxy]'`` even though ``litellm_enterprise``
is installed. Batch pass-through spend then stays $0. See BerriAI/litellm#60039.
"""

import importlib
import sys
from typing import Final

import pytest

import litellm.proxy
from litellm.proxy.hooks import PROXY_HOOKS, get_proxy_hook


def test_managed_files_hook_registered():
    pytest.importorskip("litellm_enterprise")
    assert "managed_files" in PROXY_HOOKS
    hook_cls = get_proxy_hook("managed_files")
    assert hook_cls.__name__ == "_PROXY_LiteLLMManagedFiles"


def test_managed_vector_stores_hook_registered():
    pytest.importorskip("litellm_enterprise")
    assert "managed_vector_stores" in PROXY_HOOKS
    hook_cls = get_proxy_hook("managed_vector_stores")
    assert hook_cls.__name__ == "_PROXY_LiteLLMManagedVectorStores"


def test_isolation_module_does_not_pull_in_proxy_utils(monkeypatch: pytest.MonkeyPatch):
    """Layering guard: litellm.llms.* must not transitively import
    litellm.proxy.utils, which would reintroduce the import cycle."""
    for mod in [
        "litellm.proxy.utils",
        "litellm.proxy.management_endpoints.common_utils",
        "litellm.llms.base_llm.managed_resources.isolation",
    ]:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    importlib.import_module("litellm.llms.base_llm.managed_resources.isolation")
    assert "litellm.proxy.utils" not in sys.modules
    assert "litellm.proxy.management_endpoints.common_utils" not in sys.modules


def _reimport_proxy_hooks(monkeypatch: pytest.MonkeyPatch):
    """Re-run ``litellm.proxy.hooks`` init against the current ``sys.modules`` stubs."""
    monkeypatch.delitem(sys.modules, "litellm.proxy.hooks")
    monkeypatch.delattr(litellm.proxy, "hooks")
    return importlib.import_module("litellm.proxy.hooks")


def test_managed_hooks_register_when_litellm_enterprise_shim_is_absent(monkeypatch: pytest.MonkeyPatch):
    """PyPI wheel: no ``litellm.enterprise``, but ``litellm_enterprise`` is installed."""
    pytest.importorskip("litellm_enterprise")
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles
    from litellm_enterprise.proxy.hooks.managed_vector_stores import PROXY_LiteLLMManagedVectorStores

    monkeypatch.setitem(sys.modules, "litellm.enterprise", None)
    monkeypatch.setitem(sys.modules, "litellm.enterprise.enterprise_hooks", None)

    wheel_install_hooks: Final = _reimport_proxy_hooks(monkeypatch)

    assert wheel_install_hooks.get_proxy_hook("managed_files") is PROXY_LiteLLMManagedFiles
    assert wheel_install_hooks.get_proxy_hook("managed_vector_stores") is PROXY_LiteLLMManagedVectorStores


def test_proxy_hooks_import_when_litellm_enterprise_is_absent(monkeypatch: pytest.MonkeyPatch):
    """SDK install: neither ``litellm.enterprise`` nor ``litellm_enterprise`` is present."""
    monkeypatch.setitem(sys.modules, "litellm.enterprise", None)
    monkeypatch.setitem(sys.modules, "litellm.enterprise.enterprise_hooks", None)
    enterprise_modules: Final = [
        module for module in sys.modules if module == "litellm_enterprise" or module.startswith("litellm_enterprise.")
    ]
    for name in enterprise_modules:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "litellm_enterprise", None)

    hooks_without_enterprise: Final = _reimport_proxy_hooks(monkeypatch)

    assert "managed_files" not in hooks_without_enterprise.PROXY_HOOKS
    assert "managed_vector_stores" not in hooks_without_enterprise.PROXY_HOOKS
    assert "parallel_request_limiter" in hooks_without_enterprise.PROXY_HOOKS
