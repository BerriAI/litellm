import importlib
import json
import os
from typing import Final

import pytest

import litellm
import litellm.utils
from litellm._lazy_imports_registry import LAZY_ATTRIBUTES
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter


def _declared(location: tuple[str, str]) -> object:
    module_path, attr_name = location
    return getattr(importlib.import_module(module_path, package="litellm"), attr_name)


@pytest.mark.parametrize("name", sorted(LAZY_ATTRIBUTES["litellm"]))
def test_litellm_attribute_is_the_declared_object(name: str):
    assert getattr(litellm, name) is _declared(LAZY_ATTRIBUTES["litellm"][name])


@pytest.mark.parametrize("name", sorted(LAZY_ATTRIBUTES["litellm.utils"]))
def test_utils_attribute_is_the_same_object_from_litellm_and_litellm_utils(name: str):
    expected: Final = _declared(LAZY_ATTRIBUTES["litellm.utils"][name])
    assert getattr(litellm.utils, name) is expected
    assert getattr(litellm, name) is expected


@pytest.mark.parametrize(
    ("instance_name", "class_name"),
    [
        ("in_memory_llm_clients_cache", "LLMClientCache"),
        ("openaiOSeriesConfig", "OpenAIOSeriesConfig"),
        ("openAIGPTConfig", "OpenAIGPTConfig"),
        ("openAIGPTAudioConfig", "OpenAIGPTAudioConfig"),
        ("openAIGPT5Config", "OpenAIGPT5Config"),
        ("nvidiaNimConfig", "NvidiaNimConfig"),
        ("nvidiaNimEmbeddingConfig", "NvidiaNimEmbeddingConfig"),
        ("priority_reservation_settings", "PriorityReservationSettings"),
        ("logging_callback_manager", "LoggingCallbackManager"),
    ],
)
def test_lazy_instance_is_a_single_instance_of_its_class(instance_name: str, class_name: str):
    instance: Final = getattr(litellm, instance_name)
    assert type(instance) is getattr(litellm, class_name)
    assert getattr(litellm, instance_name) is instance


def test_module_level_http_clients_use_request_timeout(monkeypatch: pytest.MonkeyPatch):
    client_names: Final = ("module_level_client", "module_level_aclient")
    monkeypatch.setattr(litellm, "request_timeout", 7)
    for client_name in client_names:
        monkeypatch.delitem(vars(litellm), client_name, raising=False)
    try:
        assert litellm.module_level_client.timeout == 7
        assert litellm.module_level_aclient.timeout == 7
        assert litellm.module_level_client is litellm.module_level_client
    finally:
        for client_name in client_names:
            vars(litellm).pop(client_name, None)


def test_provider_list_lists_every_provider():
    assert litellm.provider_list == list(litellm.LlmProviders)


@pytest.mark.parametrize(
    "name",
    [
        "proxy",
        "guardrails",
        "harness",
        "_service_logger",
        "fine_tuning",
        "anthropic_interface",
        "messages",
        "router",
        "router_api",
        "router_config",
        "router_core",
        "router_deprecated",
        "router_host",
        "router_python_host",
        "router_rust",
        "router_strategy",
        "router_utils",
    ],
)
def test_submodule_attribute_is_the_submodule(name: str):
    assert getattr(litellm, name) is importlib.import_module(f"litellm.{name}")


def test_anthropic_attribute_is_the_anthropic_interface():
    assert litellm.anthropic is importlib.import_module("litellm.anthropic_interface")


@pytest.mark.parametrize("module", [litellm, litellm.utils])
def test_unknown_attribute_raises_attribute_error(module: object):
    with pytest.raises(AttributeError, match="not_a_litellm_attribute"):
        getattr(module, "not_a_litellm_attribute")
    assert not hasattr(module, "not_a_litellm_attribute")


def test_litellm_instances_are_not_attributes_of_litellm_utils():
    assert not hasattr(litellm.utils, "module_level_client")


@pytest.mark.parametrize("name", ["DualCache", "KeyManagementSystem", "all_litellm_params", "get_modified_max_tokens"])
def test_names_litellm_utils_exported_before_lazy_loading_still_import_from_it(name: str):
    """`litellm.utils` imported these at module level up to 1.80, so callers import them from there."""
    assert getattr(litellm.utils, name) is _declared(LAZY_ATTRIBUTES["litellm"][name])


@pytest.mark.parametrize("name", sorted(LAZY_ATTRIBUTES["litellm"]))
def test_litellm_lazy_attribute_resolves_from_litellm_utils(name: str):
    assert getattr(litellm.utils, name) is getattr(litellm, name)


def test_disable_lazy_loading_resolves_every_lazy_attribute_at_import():
    result: Final = run_child_interpreter(
        "import json, litellm\n"
        "from litellm._lazy_imports import _LITELLM_FACTORIES\n"
        "from litellm._lazy_imports_registry import LAZY_ATTRIBUTES\n"
        "print(json.dumps(sorted(\n"
        "    [n for n in [*LAZY_ATTRIBUTES['litellm'], *_LITELLM_FACTORIES] if n not in vars(litellm)]\n"
        "    + [n for n in LAZY_ATTRIBUTES['litellm.utils'] if n not in vars(litellm.utils)]\n"
        ")))\n",
        env={**os.environ, "LITELLM_DISABLE_LAZY_LOADING": "1"},
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.parametrize(
    "module",
    ["litellm.litellm_core_utils.get_litellm_params", "litellm.batches.batch_utils", "litellm.types.utils"],
)
def test_kwargs_funnel_and_its_importers_load_first_in_fresh_process(module: str):
    """These modules are often the first to pull in litellm.types.utils, and the WIF key sets shared between
    the funnel and all_litellm_params must not turn that into a cycle."""
    result = run_child_interpreter(f"import {module}", timeout=120)
    assert result.returncode == 0, result.stderr


def test_the_otel_trace_context_module_loads_without_the_otel_sdk():
    """Routes that forward trace headers import it whether or not OTel V2 is on. Pydantic plugins are off because
    the logfire plugin the ci group installs loads the SDK as soon as litellm is imported."""
    result: Final = run_child_interpreter(
        "import sys, litellm.integrations.otel.plumbing.context\n"
        "print(any(name.startswith('opentelemetry.sdk') for name in sys.modules))\n",
        env={**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"},
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "False"


def test_a_route_forwards_the_callers_traceparent_when_the_otel_sdk_is_not_installed():
    """A proxy whose OTel API provider is not the SDK (ddtrace) still relays pass-through, MCP and A2A calls."""
    result: Final = run_child_interpreter(
        "import sys\n"
        "class NoSdk:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'opentelemetry.sdk' or name.startswith('opentelemetry.sdk.'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, NoSdk())\n"
        "from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags\n"
        "from litellm.integrations.otel.plumbing.context import inject_trace_context\n"
        "span = NonRecordingSpan(SpanContext(1, 2, is_remote=False, trace_flags=TraceFlags(1)))\n"
        "caller = '00-' + 'a' * 32 + '-' + 'b' * 16 + '-01'\n"
        "print(inject_trace_context({'traceparent': caller}, span)['traceparent'] == caller)\n",
        env={**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"},
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "True"


def test_naming_a_requests_trace_id_loads_no_otel_trace_naming_without_the_ignore_flag():
    result: Final = run_child_interpreter(
        "import os, sys\n"
        "os.environ.pop('OTEL_IGNORE_CONTEXT_PROPAGATION', None)\n"
        "from litellm.proxy.litellm_pre_call_utils import add_otel_trace_id_to_request\n"
        "add_otel_trace_id_to_request({}, 'metadata', None)\n"
        "print('litellm.integrations.otel.plumbing.named_trace' in sys.modules)\n",
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "False"


def test_importing_litellm_leaves_file_locking_unloaded():
    """filelock 4.3.2 installs a process-wide audit hook when imported, which slows every id() and deepcopy (#62054)."""
    result: Final = run_child_interpreter(
        "import json, sys, litellm\nprint(json.dumps('filelock' in sys.modules))\n",
        env={**os.environ, "LITELLM_DISABLE_LAZY_LOADING": ""},
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) is False
