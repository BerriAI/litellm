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


def test_every_litellm_attribute_is_the_declared_object_in_a_fresh_process():
    result: Final = run_child_interpreter(
        "import importlib, json, litellm\n"
        "from litellm._lazy_imports_registry import LAZY_ATTRIBUTES\n"
        "print(json.dumps(sorted(\n"
        "    name for name, (module, attr) in LAZY_ATTRIBUTES['litellm'].items()\n"
        "    if getattr(litellm, name) is not getattr(importlib.import_module(module, package='litellm'), attr)\n"
        ")))\n",
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []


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


_NAMES_LITELLM_UTILS_BINDS_TO_ITS_OWN_OBJECT: Final = frozenset(
    {"Field", "Function", "ModelInfo", "Protocol", "deployment_model_info", "print_verbose", "runtime_checkable"}
)


@pytest.mark.parametrize("name", sorted(set(LAZY_ATTRIBUTES["litellm"]) - _NAMES_LITELLM_UTILS_BINDS_TO_ITS_OWN_OBJECT))
def test_litellm_lazy_attribute_resolves_from_litellm_utils(name: str):
    assert getattr(litellm.utils, name) is getattr(litellm, name)


_LAZY: Final = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_LAZY_LOADING": "1"}


def test_import_without_opting_in_loads_providers_and_leaves_already_lazy_names_for_first_use():
    env: Final = {key: value for key, value in os.environ.items() if key != "LITELLM_LAZY_LOADING"}
    result: Final = run_child_interpreter(
        "import json, sys, litellm\n"
        "from litellm._lazy_imports_already_lazy import ALREADY_LAZY\n"
        "print(json.dumps({\n"
        "    'anthropic': 'litellm.llms.anthropic.chat.transformation' in sys.modules,\n"
        "    'bound': sorted(n for n in ALREADY_LAZY['litellm'] if n in vars(litellm)),\n"
        "}))\n",
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == {"anthropic": True, "bound": []}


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
        timeout=120,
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
    result = run_child_interpreter(f"import {module}", env=_LAZY, timeout=120)
    assert result.returncode == 0, result.stderr


_FIRST_USES_IN_A_FRESH_PROCESS: Final = {
    "a litellm.utils name imported from litellm": (
        "from litellm import get_supported_openai_params\n"
        "print('temperature' in get_supported_openai_params('gpt-4o', custom_llm_provider='openai'))\n"
    ),
    "an interaction bridged to the Responses API": (
        "from litellm.interactions.litellm_responses_transformation.handler import (\n"
        "    LiteLLMResponsesInteractionsHandler,\n"
        ")\n"
        "response = LiteLLMResponsesInteractionsHandler().interactions_api_handler(\n"
        "    model='gpt-4o-mini', input='hi', optional_params={}, mock_response='pong', api_key='unused'\n"
        ")\n"
        "print(response.outputs == [{'type': 'text', 'text': 'pong'}])\n"
    ),
    "litellm.utils without the gateway's JSON parser": (
        "import sys\n"
        "sys.modules['meteorjson'] = None\n"
        "import litellm.utils\n"
        "print(bool(litellm.utils.get_bundled_model_cost_map()))\n"
    ),
}


@pytest.mark.parametrize("script", _FIRST_USES_IN_A_FRESH_PROCESS.values(), ids=_FIRST_USES_IN_A_FRESH_PROCESS)
def test_first_use_works_in_fresh_process(script: str):
    result: Final = run_child_interpreter(
        script, env=_LAZY, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "True"


_EVERY_LAZY_NAME_READ_AT_ONCE: Final = (
    "import json, threading\n"
    "import litellm\n"
    "from litellm._lazy_imports import lazy_names\n"
    "names = sorted(lazy_names('litellm'))\n"
    "failed = {}\n"
    "barrier = threading.Barrier(len(names))\n"
    "def read(name):\n"
    "    barrier.wait()\n"
    "    try:\n"
    "        getattr(litellm, name)\n"
    "    except BaseException as error:\n"
    "        failed[name] = f'{type(error).__name__}: {error}'\n"
    "threads = [threading.Thread(target=read, args=(name,), daemon=True) for name in names]\n"
    "for thread in threads:\n"
    "    thread.start()\n"
    "for thread in threads:\n"
    "    thread.join(240)\n"
    "stuck = sorted(name for name, thread in zip(names, threads) if thread.is_alive())\n"
    "def loads_alone(name):\n"
    "    try:\n"
    "        getattr(litellm, name)\n"
    "    except BaseException:\n"
    "        return False\n"
    "    return True\n"
    "print(json.dumps({\n"
    "    'threads': len(names),\n"
    "    'stuck': stuck,\n"
    "    'failed_only_under_threads': {} if stuck else {n: e for n, e in sorted(failed.items()) if loads_alone(n)},\n"
    "}))\n"
)


@pytest.mark.parametrize("attempt", range(3))
def test_threads_reading_every_lazy_name_for_the_first_time_at_once_all_get_it(attempt: int):
    result: Final = run_child_interpreter(
        _EVERY_LAZY_NAME_READ_AT_ONCE, env=_LAZY, timeout=300
    )
    assert result.returncode == 0, result.stderr
    report: Final = json.loads(result.stdout.splitlines()[-1])
    assert report["threads"] > 100, report
    assert report["stuck"] == [], f"attempt {attempt}: threads never returned\n{result.stderr}"
    assert report["failed_only_under_threads"] == {}, f"attempt {attempt}"


_LAZY_NAME_READ_BY_A_MODULE_ANOTHER_THREAD_WAITS_FOR: Final = (
    "import pathlib, sys, tempfile, threading\n"
    "import litellm\n"
    "from litellm._provider_install import import_on_first_use\n"
    "folder = pathlib.Path(tempfile.mkdtemp())\n"
    "(folder / 'reads_lazy_name.py').write_text(\n"
    "    'import sys, time, litellm\\n'\n"
    "    'sys.in_body.set()\\n'\n"
    "    'sys.other_thread_started.wait(60)\\n'\n"
    "    'time.sleep(1)\\n'\n"
    "    'cost = litellm.completion_cost\\n'\n"
    ")\n"
    "(folder / 'waits_for_it.py').write_text(\n"
    "    'import sys\\n'\n"
    "    'sys.in_body.wait(60)\\n'\n"
    "    'sys.other_thread_started.set()\\n'\n"
    "    'import reads_lazy_name\\n'\n"
    ")\n"
    "sys.path.insert(0, str(folder))\n"
    "sys.in_body = threading.Event()\n"
    "sys.other_thread_started = threading.Event()\n"
    "def plain_import():\n"
    "    import reads_lazy_name\n"
    "threads = [\n"
    "    threading.Thread(target=plain_import, daemon=True),\n"
    "    threading.Thread(target=import_on_first_use, args=('waits_for_it',), daemon=True),\n"
    "]\n"
    "for thread in threads:\n"
    "    thread.start()\n"
    "for thread in threads:\n"
    "    thread.join(30)\n"
    "print(not any(thread.is_alive() for thread in threads) and 'cost' in vars(sys.modules['reads_lazy_name']))\n"
)


def test_module_reading_a_lazy_name_while_a_lazy_import_waits_for_that_module_does_not_hang():
    result: Final = run_child_interpreter(
        _LAZY_NAME_READ_BY_A_MODULE_ANOTHER_THREAD_WAITS_FOR,
        env=_LAZY,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "True", result.stderr


_FORK_WHILE_ANOTHER_THREAD_LOADS_A_LAZY_NAME: Final = (
    "import os, pathlib, signal, sys, tempfile, threading\n"
    "import litellm\n"
    "from litellm._provider_install import import_on_first_use\n"
    "folder = pathlib.Path(tempfile.mkdtemp())\n"
    "(folder / 'still_loading.py').write_text('import sys\\nsys.in_body.set()\\nsys.forked.wait(60)\\n')\n"
    "sys.path.insert(0, str(folder))\n"
    "sys.in_body = threading.Event()\n"
    "sys.forked = threading.Event()\n"
    "threading.Thread(target=import_on_first_use, args=('still_loading',), daemon=True).start()\n"
    "assert sys.in_body.wait(60)\n"
    "pid = os.fork()\n"
    "if pid == 0:\n"
    "    signal.alarm(60)\n"
    "    os._exit(0 if callable(litellm.completion_cost) else 1)\n"
    "_, status = os.waitpid(pid, 0)\n"
    "sys.forked.set()\n"
    "print(status == 0)\n"
)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_process_forked_while_another_thread_loads_a_lazy_name_can_load_lazy_names():
    result: Final = run_child_interpreter(
        _FORK_WHILE_ANOTHER_THREAD_LOADS_A_LAZY_NAME,
        env=_LAZY,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "True", result.stderr


@pytest.mark.parametrize(
    ("module", "name", "origin"),
    [
        ("litellm.llms.openai.openai", "ResponsesAPIStreamEvents", "litellm.types.llms.openai"),
        ("litellm.llms.openai.responses.transformation", "ResponsesAPIResponse", "litellm.types.llms.openai"),
        ("litellm.llms.azure.responses.transformation", "ResponsesAPIResponse", "litellm.types.llms.openai"),
        ("litellm.llms.azure.files.handler", "ResponsesAPIResponse", "litellm.types.llms.openai"),
        ("litellm.assistants.main", "ResponsesAPIStreamEvents", "litellm.types.llms.openai"),
        ("litellm.assistants.main", "CustomPricingLiteLLMParams", "litellm.types.router"),
        ("litellm.assistants.utils", "ResponsesAPIStreamEvents", "litellm.types.llms.openai"),
        ("litellm.files.main", "CustomPricingLiteLLMParams", "litellm.types.router"),
        ("litellm.fine_tuning.main", "CustomPricingLiteLLMParams", "litellm.types.router"),
        ("litellm.rerank_api.main", "CustomPricingLiteLLMParams", "litellm.types.router"),
        ("litellm.llms.anthropic.common_utils", "is_claude_model_target", "litellm.litellm_core_utils.claude_targets"),
        ("litellm.llms.anthropic.common_utils", "is_claude_tool_target", "litellm.litellm_core_utils.claude_targets"),
        (
            "litellm.llms.anthropic.common_utils",
            "ANTHROPIC_OAUTH_FORWARD_PROVIDERS",
            "litellm.litellm_core_utils.anthropic_oauth_forwarding",
        ),
        (
            "litellm.llms.anthropic.common_utils",
            "resolve_used_client_oauth_token",
            "litellm.litellm_core_utils.anthropic_oauth_forwarding",
        ),
        (
            "litellm.integrations.anthropic_cache_control_hook",
            "supports_anthropic_cache_control",
            "litellm.llms.anthropic.common_utils",
        ),
        (
            "litellm.integrations.anthropic_cache_control_hook",
            "is_claude_code_one_shot_subagent_request",
            "litellm.llms.anthropic.common_utils",
        ),
        (
            "litellm.integrations.anthropic_cache_control_hook",
            "tool_call_is_rebuilt_as_server_tool_use",
            "litellm.llms.anthropic.common_utils",
        ),
        ("litellm.llms.custom_httpx.http_handler", "TCPConnector", "aiohttp"),
        ("litellm.llms.custom_httpx.http_handler", "ClientSession", "aiohttp"),
        ("litellm.llms.custom_httpx.http_handler", "DummyCookieJar", "aiohttp"),
        (
            "litellm.llms.custom_httpx.http_handler",
            "build_pool_wait_trace_config",
            "litellm.llms.custom_httpx.aiohttp_pool_diagnostics",
        ),
    ],
)
def test_name_a_module_exposed_before_lazy_loading_is_still_the_object_its_origin_defines(
    module: str, name: str, origin: str, monkeypatch: pytest.MonkeyPatch
):
    host: Final = importlib.import_module(module)
    monkeypatch.delitem(vars(host), name, raising=False)

    assert getattr(host, name) is getattr(importlib.import_module(origin), name)


@pytest.mark.parametrize("module", ["litellm.files.main", "litellm.llms.anthropic.common_utils", "litellm.rust_bridge"])
def test_module_that_forwards_names_raises_attribute_error_for_a_name_it_never_had(module: str):
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = getattr(importlib.import_module(module), "no_such_name")


def test_rust_bridge_submodule_is_an_attribute_of_the_package_without_importing_it_first(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm.rust_bridge

    monkeypatch.delitem(vars(litellm.rust_bridge), "catalog", raising=False)

    assert litellm.rust_bridge.catalog is importlib.import_module("litellm.rust_bridge.catalog")
