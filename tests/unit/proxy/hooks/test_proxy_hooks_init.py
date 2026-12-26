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
"""

import importlib
import sys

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


def test_isolation_module_does_not_pull_in_proxy_utils(monkeypatch):
    """Layering guard: litellm.llms.* must not transitively import
    litellm.proxy.utils, which would reintroduce the import cycle."""
    import importlib
    import sys

    for mod in [
        "litellm.proxy.utils",
        "litellm.proxy.management_endpoints.common_utils",
        "litellm.llms.base_llm.managed_resources.isolation",
    ]:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    importlib.import_module("litellm.llms.base_llm.managed_resources.isolation")
    assert "litellm.proxy.utils" not in sys.modules
    assert "litellm.proxy.management_endpoints.common_utils" not in sys.modules


def test_managed_hooks_register_from_litellm_enterprise_when_enterprise_package_missing(
    monkeypatch,
):
    """PyPI wheel layout: no `litellm.enterprise`, but `litellm_enterprise`
    (installed by the proxy extra) provides the hook classes. They must still
    register, otherwise managed files / batch cost tracking silently vanish
    on pip installs while working in the Docker image."""
    pytest.importorskip("litellm_enterprise")
    from litellm_enterprise.proxy.hooks.managed_files import (
        PROXY_LiteLLMManagedFiles,
    )
    from litellm_enterprise.proxy.hooks.managed_vector_stores import (
        PROXY_LiteLLMManagedVectorStores,
    )

    # Simulate the wheel: importing litellm.enterprise.enterprise_hooks fails.
    monkeypatch.setitem(sys.modules, "litellm.enterprise", None)
    monkeypatch.setitem(sys.modules, "litellm.enterprise.enterprise_hooks", None)
    monkeypatch.delitem(sys.modules, "litellm.proxy.hooks", raising=False)
    monkeypatch.delattr(litellm.proxy, "hooks", raising=False)

    wheel_hooks = importlib.import_module("litellm.proxy.hooks")

    assert wheel_hooks.get_proxy_hook("managed_files") is PROXY_LiteLLMManagedFiles
    assert (
        wheel_hooks.get_proxy_hook("managed_vector_stores")
        is PROXY_LiteLLMManagedVectorStores
    )
