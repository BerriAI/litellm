import json
import os
import pkgutil
import textwrap
from typing import Final

import pytest

from litellm.rust_bridge import host
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

pytestmark = pytest.mark.requires_rust_extension

_ENV: Final = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_LAZY_LOADING": "1"}
_INPUT_TOKENS: Final = 5
_OUTPUT_TOKENS: Final = 4

_PROVIDER = textwrap.dedent(
    f"""
    import asyncio, json, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from litellm.rust_bridge import _rust, catalog
    from litellm.rust_bridge.catalog import Feature, Route, RouteRule
    from litellm.rust_bridge.configuration import Rollout

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(self.path)
            body = json.dumps({{
                "id": "msg_cold",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [{{"type": "text", "text": "cold"}}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {{"input_tokens": {_INPUT_TOKENS}, "output_tokens": {_OUTPUT_TOKENS}}},
            }}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    request = {{
        "model": "anthropic/claude-sonnet-5",
        "messages": [{{"role": "user", "content": "Hello"}}],
        "max_tokens": 32,
        "api_key": "<API_KEY>",
        "api_base": f"http://127.0.0.1:{{server.server_port}}",
    }}

    def served_by_rust(response):
        from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict

        return (get_hidden_params_dict(response).get("additional_headers") or {{}}).get("x-litellm-rust") == "true"
    """
)


def _report(script: str, *, timeout: float = 120) -> dict[str, object]:
    result: Final = run_child_interpreter(_PROVIDER + textwrap.dedent(script), env=_ENV, timeout=timeout)
    assert result.returncode == 0, result.stderr
    report: Final = json.loads(result.stdout.splitlines()[-1])
    assert isinstance(report, dict), result.stdout
    return report


def test_first_call_in_a_process_is_served_by_rust_and_logged_with_its_cost() -> None:
    report: Final = _report(
        """
        catalog.RULES = (RouteRule(Route.MESSAGES, Rollout.RUST_REQUIRED), *catalog.RULES)
        import litellm
        from litellm.integrations.custom_logger import CustomLogger

        logged = []
        done = threading.Event()

        class Recorder(CustomLogger):
            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                logged.append(kwargs.get("response_cost"))
                done.set()

        litellm.callbacks = [Recorder()]

        async def call():
            response = await litellm.anthropic.messages.acreate(**request)
            await asyncio.to_thread(done.wait, 30)
            return response

        started_before = _rust.process_state_started()
        response = asyncio.run(call())
        row = litellm.model_cost["claude-sonnet-5"]
        print(json.dumps({
            "text": response["content"][0]["text"],
            "native_runtime": [started_before, _rust.process_state_started()],
            "requests": len(requests),
            "logged": logged,
            "input_rate": row["input_cost_per_token"],
            "output_rate": row["output_cost_per_token"],
        }))
        """
    )

    assert report["text"] == "cold", report
    assert report["native_runtime"] == [False, True], report
    assert report["requests"] == 1, report
    input_rate, output_rate = report["input_rate"], report["output_rate"]
    assert isinstance(input_rate, float) and isinstance(output_rate, float), report
    assert report["logged"] == [pytest.approx(_INPUT_TOKENS * input_rate + _OUTPUT_TOKENS * output_rate)], report


_HOST_MODULES: Final = tuple(
    module.name for module in pkgutil.walk_packages(host.__path__, prefix=f"{host.__name__}.") if not module.ispkg
)


@pytest.mark.parametrize("module", _HOST_MODULES)
def test_host_module_rust_imports_by_name_loads_before_any_call(module: str) -> None:
    result: Final = run_child_interpreter(
        f"import importlib; importlib.import_module({module!r})", env=_ENV, timeout=120
    )

    assert result.returncode == 0, result.stderr


def test_threads_making_their_first_calls_at_once_through_rust_and_python_are_all_served() -> None:
    report: Final = _report(
        """
        catalog.RULES = (
            RouteRule(Route.CHAT_COMPLETIONS, Rollout.PYTHON_ONLY, features=frozenset({Feature.DROP_PARAMS})),
            RouteRule(Route.CHAT_COMPLETIONS, Rollout.RUST_REQUIRED),
            RouteRule(Route.MESSAGES, Rollout.RUST_REQUIRED),
        )
        import litellm

        async def messages():
            await litellm.anthropic.messages.acreate(**request)
            return "messages"

        def engine(response):
            return "rust" if served_by_rust(response) else "python"

        calls = (
            lambda: engine(litellm.completion(**request)),
            lambda: engine(asyncio.run(litellm.acompletion(**request))),
            lambda: engine(litellm.completion(**request, drop_params=True)),
            lambda: asyncio.run(messages()),
        ) * 3
        start = threading.Barrier(len(calls))
        outcomes = []

        def run(call):
            start.wait()
            try:
                outcomes.append(call())
            except BaseException as error:
                outcomes.append(repr(error))

        workers = [threading.Thread(target=run, args=(call,)) for call in calls]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        print(json.dumps({"outcomes": sorted(outcomes), "requests": len(requests)}))
        """
    )

    assert report == {"outcomes": ["messages"] * 3 + ["python"] * 3 + ["rust"] * 6, "requests": 12}


@pytest.mark.parametrize("python_first", (True, False), ids=("python_first", "rust_first"))
def test_first_calls_in_a_process_follow_the_rules_to_python_and_to_rust(python_first: bool) -> None:
    report: Final = _report(
        f"""
        catalog.RULES = (
            RouteRule(Route.CHAT_COMPLETIONS, Rollout.PYTHON_ONLY, features=frozenset({{Feature.DROP_PARAMS}})),
            RouteRule(Route.CHAT_COMPLETIONS, Rollout.RUST_REQUIRED),
        )
        import litellm

        def call(drop_params):
            extra = {{"drop_params": True}} if drop_params else {{}}
            response = litellm.completion(**request, **extra)
            return [response.choices[0].message.content, served_by_rust(response)]

        order = (True, False) if {python_first} else (False, True)
        results = {{("python" if drop_params else "rust"): call(drop_params) for drop_params in order}}
        print(json.dumps({{**results, "requests": len(requests)}}))
        """
    )

    assert report == {"python": ["cold", False], "rust": ["cold", True], "requests": 2}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork only")
def test_child_forked_before_any_call_makes_its_first_call_through_rust() -> None:
    report: Final = _report(
        """
        catalog.RULES = (RouteRule(Route.MESSAGES, Rollout.RUST_REQUIRED), *catalog.RULES)
        import os
        import litellm
        from litellm.integrations.custom_logger import CustomLogger

        logged = []
        done = threading.Event()

        class Recorder(CustomLogger):
            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                logged.append(kwargs.get("response_cost"))
                done.set()

        litellm.callbacks = [Recorder()]

        async def call():
            response = await litellm.anthropic.messages.acreate(**request)
            await asyncio.to_thread(done.wait, 30)
            return response["content"][0]["text"]

        def child():
            try:
                served = asyncio.run(call()) == "cold" and _rust.process_state_started()
                return 0 if served and len(logged) == 1 and logged[0] > 0 else 1
            except BaseException:
                return 2

        pid = os.fork()
        if pid == 0:
            os._exit(child())
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        print(json.dumps({"child": status, "parent_runtime": _rust.process_state_started(), "requests": len(requests)}))
        """
    )

    assert report == {"child": 0, "parent_runtime": False, "requests": 1}
