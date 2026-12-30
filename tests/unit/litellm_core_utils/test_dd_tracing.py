import json
from dataclasses import dataclass
from typing import Final
from unittest.mock import MagicMock, patch

import pytest


from litellm.litellm_core_utils import dd_tracing
from litellm.litellm_core_utils.dd_tracing import (
    set_active_span_tag,
    should_use_dd_profiler,
    _should_use_dd_tracer,
)
from litellm.litellm_core_utils.dd_tracing import tracer as dd_tracer


def test_dd_tracer_when_package_exists():
    with patch("litellm.litellm_core_utils.dd_tracing.should_use_dd_tracer", True):
        """
        Operations works as expected when ddtrace is installed and USE_DDTRACE is True
        """
        # Create a mock tracer with the necessary methods
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.trace.return_value.__enter__.return_value = mock_span

        with patch("litellm.litellm_core_utils.dd_tracing.tracer", mock_tracer):
            # Test the trace context manager
            with dd_tracer.trace("test_operation") as span:
                assert span is not None

            # Test the wrapper decorator
            @dd_tracer.wrap(name="test_function")
            def sample_function():
                return "test"

            result = sample_function()
            assert result == "test"


def test_dd_tracer_when_package_not_exists():
    """
    Operations works as expected when ddtrace is not installed and USE_DDTRACE is False
    """
    with patch("litellm.litellm_core_utils.dd_tracing.should_use_dd_tracer", False):
        # Test the trace context manager with null tracer
        with dd_tracer.trace("test_operation") as span:
            assert span is not None
            # Verify null span methods don't raise exceptions
            span.finish()

        # Test the wrapper decorator with null tracer
        @dd_tracer.wrap(name="test_function")
        def sample_function():
            return "test"

        result = sample_function()
        assert result == "test"


def test_should_use_dd_tracer():
    """
    Test that the should_use_dd_tracer function works as expected
    """
    with patch(
        "litellm.litellm_core_utils.dd_tracing.get_secret_bool"
    ) as mock_get_secret:
        # Test when USE_DDTRACE is True

        mock_get_secret.return_value = True
        assert _should_use_dd_tracer() is True
        mock_get_secret.assert_called_once_with("USE_DDTRACE", False)

        # Reset the mock for the next test
        mock_get_secret.reset_mock()

        # Test when USE_DDTRACE is False
        mock_get_secret.return_value = False
        assert _should_use_dd_tracer() is False
        mock_get_secret.assert_called_once_with("USE_DDTRACE", False)


def test_should_use_dd_profiler():
    """
    Test that the should_use_dd_profiler function works as expected
    """
    with patch(
        "litellm.litellm_core_utils.dd_tracing.get_secret_bool"
    ) as mock_get_secret:
        # Test when USE_DDPROFILER is True

        mock_get_secret.return_value = True
        assert should_use_dd_profiler() is True
        mock_get_secret.assert_called_once_with("USE_DDPROFILER", False)

        # Reset the mock for the next test
        mock_get_secret.reset_mock()

        # Test when USE_DDPROFILER is False
        mock_get_secret.return_value = False
        assert should_use_dd_profiler() is False
        mock_get_secret.assert_called_once_with("USE_DDPROFILER", False)


@dataclass(frozen=True)
class _CurrentSpanTracer:
    span: object

    def current_span(self) -> object:
        return self.span


class _SetTagOnlySpan:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value


def test_set_active_span_tag_uses_set_tag_on_a_span_without_set_tag_str(monkeypatch: pytest.MonkeyPatch) -> None:
    span: Final = _SetTagOnlySpan()
    monkeypatch.setattr(dd_tracing, "tracer", _CurrentSpanTracer(span))

    assert set_active_span_tag("litellm.call_id", "call-1") is True
    assert span.tags == {"litellm.call_id": "call-1"}


def test_set_active_span_tag_reports_false_for_a_span_that_takes_no_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dd_tracing, "tracer", _CurrentSpanTracer(object()))

    assert set_active_span_tag("litellm.call_id", "call-1") is False


@pytest.mark.parametrize(
    "path",
    [
        "/v1beta/models/m:generateContent",
        "/v1beta/models/m:generateContent#ref",
        "/v1beta/models/m:generateContent?ref",
        "/v1beta/models/m:generateContent?ref=1",
        "/v1beta/models/m:generateContent#ref=1",
        "/v1beta/models/m:generateContent&ref=1",
    ],
)
def test_dd_tracer_startup_masks_the_key_query_in_span_urls(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.constants import REDACTED_HEADER_VALUE
    from litellm.proxy.proxy_server import ProxyStartupEvent

    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    ProxyStartupEvent.init_dd_tracer()
    try:
        with dd_global_tracer.trace("fastapi.request") as span:
            span.set_tag("http.url", f"http://proxy.test{path}?alt=sse&key=query-key-of-the-caller")
    finally:
        dd_global_tracer.configure(trace_processors=[])

    assert span.get_tag("http.url") == f"http://proxy.test{path}?alt=sse&key={REDACTED_HEADER_VALUE}"


def test_dd_tracer_startup_masks_the_key_in_the_query_string_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.constants import REDACTED_HEADER_VALUE
    from litellm.proxy.proxy_server import ProxyStartupEvent

    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    ProxyStartupEvent.init_dd_tracer()
    try:
        with dd_global_tracer.trace("fastapi.request") as span:
            span.set_tag("http.query.string", "alt=sse?key=query-key-of-the-caller&api_key=other-key-of-the-caller")
    finally:
        dd_global_tracer.configure(trace_processors=[])

    assert span.get_tag("http.query.string") == f"alt={REDACTED_HEADER_VALUE}&api_key={REDACTED_HEADER_VALUE}"


def test_dd_tracer_startup_masks_span_urls_when_ddtrace_run_loaded_ddtrace_without_use_ddtrace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.constants import REDACTED_HEADER_VALUE
    from litellm.proxy.proxy_server import ProxyStartupEvent

    monkeypatch.delenv("USE_DDTRACE", raising=False)
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: pytest.fail("patch_all ran without USE_DDTRACE"))
    ProxyStartupEvent.init_dd_tracer()
    try:
        with dd_global_tracer.trace("fastapi.request") as span:
            span.set_tag("http.url", "http://proxy.test/v1beta/models/m:generateContent?key=query-key-of-the-caller")
    finally:
        dd_global_tracer.configure(trace_processors=[])

    assert span.get_tag("http.url") == f"http://proxy.test/v1beta/models/m:generateContent?key={REDACTED_HEADER_VALUE}"


def test_dd_tracer_startup_leaves_tracing_off_when_the_operator_disabled_it(monkeypatch: pytest.MonkeyPatch) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.proxy.proxy_server import ProxyStartupEvent

    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    monkeypatch.setattr(dd_global_tracer, "enabled", False)
    ProxyStartupEvent.init_dd_tracer()

    assert dd_global_tracer.enabled is False


def test_dd_tracer_startup_leaves_the_tracer_alone_when_ddtrace_hides_its_processors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.proxy.proxy_server import ProxyStartupEvent

    configured: Final[list[object]] = []
    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    monkeypatch.delattr(dd_global_tracer, "_span_aggregator")
    monkeypatch.setattr(dd_global_tracer, "configure", lambda **kwargs: configured.append(kwargs))
    ProxyStartupEvent.init_dd_tracer()

    assert configured == []


def test_dd_tracer_startup_runs_on_a_ddtrace_release_without_ddtrace_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.proxy.proxy_server import ProxyStartupEvent

    configured: Final[list[object]] = []
    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    monkeypatch.setattr(dd_global_tracer, "configure", lambda **kwargs: configured.append(kwargs))
    monkeypatch.setitem(sys.modules, "ddtrace.trace", None)

    ProxyStartupEvent.init_dd_tracer()

    assert configured == []


def test_dd_tracer_startup_keeps_the_trace_processors_already_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    import ddtrace
    from ddtrace.trace import tracer as dd_global_tracer

    from litellm.constants import REDACTED_HEADER_VALUE
    from litellm.proxy.proxy_server import ProxyStartupEvent

    @dataclass
    class _DropsHealthChecks:
        seen: list[tuple[str, str]]

        def process_trace(self, trace):
            self.seen.extend((span.name, str(span.get_tag("http.url"))) for span in trace)
            return trace

    operator_processor: Final = _DropsHealthChecks(seen=[])
    monkeypatch.setenv("USE_DDTRACE", "true")
    monkeypatch.setenv("DD_TRACE_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ddtrace, "patch_all", lambda **_: None)
    dd_global_tracer.configure(trace_processors=[operator_processor])
    ProxyStartupEvent.init_dd_tracer()
    ProxyStartupEvent.init_dd_tracer()
    try:
        with dd_global_tracer.trace("fastapi.request") as span:
            span.set_tag("http.url", "http://proxy.test/v1beta/models/m:generateContent?key=query-key-of-the-caller")
    finally:
        dd_global_tracer.configure(trace_processors=[])

    masked: Final = f"http://proxy.test/v1beta/models/m:generateContent?key={REDACTED_HEADER_VALUE}"
    assert operator_processor.seen == [("fastapi.request", masked)]
    assert span.get_tag("http.url") == masked

