import asyncio
import unittest.mock as mock
from collections.abc import Iterator
from typing import Final, cast
from unittest.mock import MagicMock, patch

import pytest

import litellm
from litellm_enterprise.enterprise_callbacks.callback_controls import (
    EnterpriseCallbackControls,
)
from litellm.constants import X_LITELLM_DISABLE_CALLBACKS
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.datadog.datadog import DataDogLogger
from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger
from litellm.integrations.langfuse.langfuse_prompt_management import (
    LangfusePromptManagement,
)
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.integrations.otel.model.config import OpenTelemetryV2Config, is_otel_v2_enabled
from litellm.integrations.s3_v2 import S3Logger
from litellm.integrations.sqs import SQSLogger
from litellm.litellm_core_utils import litellm_logging, logging_callback_manager
from litellm.litellm_core_utils.logging_callback_manager import LoggingCallbackManager
from litellm.types.utils import StandardCallbackDynamicParams

_V1_LOGGER_ENVIRONMENT: Final = {
    "LITELLM_OTEL_V2": "false",
    "OTEL_EXPORTER": "in_memory",
    "SIGNOZ_INGESTION_ENDPOINT": "http://signoz.local",
    "LANGTRACE_API_KEY": "synthetic",
    "LOGFIRE_TOKEN": "synthetic",
    "ARIZE_SPACE_KEY": "synthetic",
    "ARIZE_API_KEY": "synthetic",
    "PHOENIX_API_KEY": "synthetic",
    "LANGFUSE_PUBLIC_KEY": "synthetic",
    "LANGFUSE_SECRET_KEY": "synthetic",
    "WANDB_API_KEY": "synthetic",
    "WANDB_PROJECT_ID": "entity/project",
}
_V1_LOGGERS: Final = (
    "otel",
    "signoz",
    "langtrace",
    "logfire",
    "arize",
    "arize_phoenix",
    "langfuse_otel",
    "weave_otel",
)


@pytest.fixture
def otel_v1(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    written_by_the_loggers: Final = (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    )
    for name in written_by_the_loggers:
        monkeypatch.setenv(name, "")
    for name, value in _V1_LOGGER_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    is_otel_v2_enabled.cache_clear()
    yield
    is_otel_v2_enabled.cache_clear()


class TestEnterpriseCallbackControls:

    @pytest.fixture
    def mock_premium_user(self):
        """Fixture to mock premium user check as True"""
        with patch.object(
            EnterpriseCallbackControls,
            "_should_allow_dynamic_callback_disabling",
            return_value=True,
        ):
            yield

    @pytest.fixture
    def mock_non_premium_user(self):
        """Fixture to mock premium user check as False"""
        with patch.object(
            EnterpriseCallbackControls,
            "_should_allow_dynamic_callback_disabling",
            return_value=False,
        ):
            yield

    @pytest.fixture
    def mock_request_headers(self):
        """Fixture to mock get_proxy_server_request_headers"""
        with patch(
            "litellm_enterprise.enterprise_callbacks.callback_controls.get_proxy_server_request_headers"
        ) as mock_headers:
            yield mock_headers

    def test_callback_disabled_langfuse_string(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that 'langfuse' string callback is disabled when specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is True

    def test_callback_disabled_langfuse_customlogger(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that LangfusePromptManagement CustomLogger instance is disabled when 'langfuse' specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        langfuse_logger = LangfusePromptManagement()
        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            langfuse_logger, litellm_params, standard_callback_dynamic_params
        )
        assert result is True

    def test_callback_disabled_s3_v2_string(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that 's3_v2' string callback is disabled when specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "s3_v2"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "s3_v2", litellm_params, standard_callback_dynamic_params
        )
        assert result is True

    def test_callback_disabled_s3_v2_customlogger(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that S3Logger CustomLogger instance is disabled when 's3_v2' specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "s3_v2"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Mock S3Logger to avoid async initialization issues
        with patch("litellm.integrations.s3_v2.S3Logger.__init__", return_value=None):
            s3_logger = S3Logger()
            result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                s3_logger, litellm_params, standard_callback_dynamic_params
            )
            assert result is True

    @pytest.mark.parametrize(
        ("callback", "disabled", "expected"),
        [
            pytest.param(S3Logger.__new__(S3Logger), ["s3"], True, id="ui-s3-stops-the-s3_v2-logger"),
            pytest.param("s3_v2", ["s3"], True, id="ui-s3-stops-s3_v2-by-name"),
            pytest.param(DataDogLogger.__new__(DataDogLogger), ["s3"], False, id="ui-s3-leaves-other-loggers"),
            pytest.param("s3", ["s3_v2"], False, id="s3_v2-leaves-the-legacy-s3-logger"),
        ],
    )
    def test_s3_in_disabled_callbacks_matches_only_the_s3_v2_logger(
        self, mock_premium_user: None, callback: object, disabled: list[str], expected: bool
    ) -> None:
        result: Final = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            callback, {}, StandardCallbackDynamicParams(litellm_disabled_callbacks=disabled)
        )

        assert result is expected

    def test_callback_disabled_datadog_string(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that 'datadog' string callback is disabled when specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "datadog"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "datadog", litellm_params, standard_callback_dynamic_params
        )
        assert result is True

    def test_callback_disabled_datadog_customlogger(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that DataDogLogger CustomLogger instance is disabled when 'datadog' specified in headers"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "datadog"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Mock DataDogLogger to avoid async initialization issues
        with patch(
            "litellm.integrations.datadog.datadog.DataDogLogger.__init__",
            return_value=None,
        ):
            datadog_logger = DataDogLogger()
            result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                datadog_logger, litellm_params, standard_callback_dynamic_params
            )
            assert result is True

    def test_multiple_callbacks_disabled(self, mock_premium_user, mock_request_headers):
        """Test that multiple callbacks can be disabled with comma-separated list"""
        mock_request_headers.return_value = {
            X_LITELLM_DISABLE_CALLBACKS: "langfuse,datadog,s3_v2"
        }
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Test each callback is disabled
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "langfuse", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "datadog", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "s3_v2", litellm_params, standard_callback_dynamic_params
            )
            is True
        )

        # Test non-disabled callback is not disabled
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "prometheus", litellm_params, standard_callback_dynamic_params
            )
            is False
        )

    def test_callback_not_disabled_when_not_in_list(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that callbacks not in the disabled list are not disabled"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "datadog", litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_callback_not_disabled_when_no_header(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that callbacks are not disabled when the header is not present"""
        mock_request_headers.return_value = {}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_no_disable_request_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        litellm_params: Final = {"proxy_server_request": {"url": "test", "headers": {"user-agent": "codex"}}}

        with caplog.at_level("DEBUG", logger="LiteLLM"):
            result: Final = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                DataDogLogger.__new__(DataDogLogger), litellm_params, StandardCallbackDynamicParams()
            )

        assert result is False
        assert caplog.records == []

    def test_header_adds_to_the_key_list_and_cannot_re_enable_what_the_key_disabled(self, mock_premium_user) -> None:
        litellm_params: Final = {"proxy_server_request": {"headers": {X_LITELLM_DISABLE_CALLBACKS: "none, Datadog"}}}
        key_disabled: Final = StandardCallbackDynamicParams(litellm_disabled_callbacks=["langfuse"])

        disabled: Final = tuple(
            name
            for name in ("langfuse", "datadog", "s3_v2")
            if EnterpriseCallbackControls.is_callback_disabled_dynamically(name, litellm_params, key_disabled)
        )

        assert disabled == ("langfuse", "datadog")

    def test_an_unusable_entry_in_the_key_list_does_not_switch_the_other_entries_off(self, mock_premium_user) -> None:
        key_disabled: Final = StandardCallbackDynamicParams(litellm_disabled_callbacks=[None, 5, " Langfuse "])

        assert EnterpriseCallbackControls.is_callback_disabled_dynamically("langfuse", {}, key_disabled) is True

    def test_callback_not_disabled_when_header_none(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that callbacks are not disabled when the header value is None"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: None}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_non_premium_user_cannot_disable_callbacks(
        self, mock_non_premium_user, mock_request_headers
    ):
        """Test that non-premium users cannot disable callbacks even with the header"""
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_case_insensitive_callback_matching(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that callback matching is case insensitive"""
        mock_request_headers.return_value = {
            X_LITELLM_DISABLE_CALLBACKS: "LANGFUSE,DataDog"
        }
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Test lowercase callbacks are disabled
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "langfuse", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "datadog", litellm_params, standard_callback_dynamic_params
            )
            is True
        )

    def test_whitespace_handling_in_disabled_callbacks(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that whitespace around callback names is handled correctly"""
        mock_request_headers.return_value = {
            X_LITELLM_DISABLE_CALLBACKS: " langfuse , datadog , s3_v2 "
        }
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "langfuse", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "datadog", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "s3_v2", litellm_params, standard_callback_dynamic_params
            )
            is True
        )

    def test_custom_logger_not_in_registry(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that CustomLogger not in registry is not disabled"""
        mock_request_headers.return_value = {
            X_LITELLM_DISABLE_CALLBACKS: "unknown_logger"
        }
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Create a mock CustomLogger that's not in the registry
        class UnknownLogger(CustomLogger):
            pass

        unknown_logger = UnknownLogger()
        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            unknown_logger, litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_exception_handling(self, mock_premium_user, mock_request_headers):
        """Test that exceptions are handled gracefully and return False"""
        # Make get_proxy_server_request_headers raise an exception
        mock_request_headers.side_effect = Exception("Test exception")
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is False

    def test_callback_disabled_via_request_body_langfuse(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that callbacks can be disabled via request body litellm_disabled_callbacks"""
        mock_request_headers.return_value = {}  # No headers
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams(
            litellm_disabled_callbacks=["langfuse"]
        )

        result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            "langfuse", litellm_params, standard_callback_dynamic_params
        )
        assert result is True

    def test_callback_disabled_via_request_body_multiple(
        self, mock_premium_user, mock_request_headers
    ):
        """Test that multiple callbacks can be disabled via request body"""
        mock_request_headers.return_value = {}  # No headers
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams(
            litellm_disabled_callbacks=["langfuse", "datadog", "s3_v2"]
        )

        # Test each callback is disabled
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "langfuse", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "datadog", litellm_params, standard_callback_dynamic_params
            )
            is True
        )
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "s3_v2", litellm_params, standard_callback_dynamic_params
            )
            is True
        )

        # Test non-disabled callback is not disabled
        assert (
            EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "prometheus", litellm_params, standard_callback_dynamic_params
            )
            is False
        )

    @pytest.mark.parametrize(
        ("callback", "expected"),
        [
            pytest.param(SQSLogger.__new__(SQSLogger), True, id="ui-sqs-stops-the-aws_sqs-logger"),
            pytest.param("aws_sqs", True, id="ui-sqs-stops-aws_sqs-by-name"),
            pytest.param(DataDogLogger.__new__(DataDogLogger), False, id="ui-sqs-leaves-other-loggers"),
        ],
    )
    def test_sqs_in_disabled_callbacks_matches_only_the_aws_sqs_logger(
        self, mock_premium_user: None, callback: object, expected: bool
    ) -> None:
        result: Final = EnterpriseCallbackControls.is_callback_disabled_dynamically(
            callback, {}, StandardCallbackDynamicParams(litellm_disabled_callbacks=["sqs"])
        )

        assert result is expected

    @pytest.mark.parametrize(
        ("listed", "stopped"),
        [
            pytest.param("otel", {"otel", "logfire"}, id="otel-and-the-unnamed-logfire-logger"),
            pytest.param("opentelemetry", {"otel", "signoz", "langtrace", "logfire"}, id="opentelemetry-legacy"),
            pytest.param("signoz", {"signoz"}, id="signoz"),
            pytest.param("langtrace", {"langtrace"}, id="langtrace"),
            pytest.param("arize", {"arize"}, id="arize"),
            pytest.param("arize_phoenix", {"arize_phoenix"}, id="arize_phoenix"),
            pytest.param("langfuse_otel", {"langfuse_otel"}, id="langfuse_otel"),
            pytest.param("Langfuse_OTEL", {"langfuse_otel"}, id="mixed-case"),
            pytest.param("weave_otel", {"weave_otel"}, id="weave_otel"),
            pytest.param("langfuse", set(), id="langfuse-is-another-logger"),
        ],
    )
    @pytest.mark.usefixtures("otel_v1", "mock_premium_user")
    def test_a_listed_name_stops_only_the_v1_loggers_it_configures(
        self, monkeypatch: pytest.MonkeyPatch, listed: str, stopped: set[str]
    ) -> None:
        def built(name: str) -> CustomLogger:
            monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
            logger: Final = litellm_logging._init_custom_logger_compatible_class(name, None, None)
            assert isinstance(logger, CustomLogger), name
            return logger

        params: Final = StandardCallbackDynamicParams(litellm_disabled_callbacks=["s3", "s3_v2", listed])
        observed: Final = {
            name
            for name in _V1_LOGGERS
            if EnterpriseCallbackControls.is_callback_disabled_dynamically(built(name), {}, params)
        }

        assert observed == stopped

    @pytest.mark.parametrize(
        ("listed", "stopped"),
        [
            ("custom_callback_api", {"generic_api"}),
            ("generic_api", {"generic_api", "sumologic", "audit_webhook", "luca"}),
            ("sumologic", set()),
        ],
    )
    def test_custom_callback_api_stops_the_generic_api_callback_alone(
        self, monkeypatch: pytest.MonkeyPatch, mock_premium_user: None, listed: str, stopped: set[str]
    ) -> None:
        monkeypatch.setattr(logging_callback_manager, "_generic_api_logger_cache", {})
        monkeypatch.setenv("SUMOLOGIC_WEBHOOK_URL", "http://sumologic.local")
        monkeypatch.setattr(
            litellm,
            "callback_settings",
            {"audit_webhook": {"callback_type": "generic_api", "endpoint": "http://audit.local", "headers": {}}},
        )

        async def loggers() -> dict[str, object]:
            return {
                "generic_api": GenericAPILogger(endpoint="http://generic.local"),
                "luca": GenericAPILogger(endpoint="http://luca.local", callback_name="luca"),
                **{
                    name: LoggingCallbackManager.add_custom_callback_generic_api_str(name)
                    for name in ("sumologic", "audit_webhook")
                },
            }

        params: Final = StandardCallbackDynamicParams(litellm_disabled_callbacks=["s3", listed])
        built: Final = asyncio.run(loggers())
        assert all(isinstance(logger, GenericAPILogger) for logger in built.values())

        assert {
            name
            for name, logger in built.items()
            if EnterpriseCallbackControls.is_callback_disabled_dynamically(logger, {}, params)
        } == stopped

    @pytest.mark.parametrize("listed", ["langfuse_otel", "otel", "opentelemetry"])
    def test_a_v2_logger_still_runs_so_it_can_close_the_span_its_other_exporters_get(
        self, mock_premium_user: None, listed: str
    ) -> None:
        logger: Final = OpenTelemetryV2(OpenTelemetryV2Config(exporter="in_memory"), callback_name="langfuse_otel")
        params: Final = StandardCallbackDynamicParams(litellm_disabled_callbacks=[listed])

        assert EnterpriseCallbackControls.is_callback_disabled_dynamically(logger, {}, params) is False

    def test_admin_can_disable_dynamic_callback_disabling(self, mock_request_headers):
        """
        Test that when admin sets allow_dynamic_callback_disabling to False,
        callbacks cannot be disabled dynamically even for premium users
        """
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Mock litellm.allow_dynamic_callback_disabling set to False
        with patch("litellm.allow_dynamic_callback_disabling", False):
            with patch("litellm.proxy.proxy_server.premium_user", True):
                result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                    "langfuse", litellm_params, standard_callback_dynamic_params
                )
                assert result is False

    def test_admin_can_enable_dynamic_callback_disabling(self, mock_request_headers):
        """
        Test that when admin sets allow_dynamic_callback_disabling to True,
        callbacks can be disabled dynamically for premium users
        """
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # Mock litellm.allow_dynamic_callback_disabling set to True
        with patch("litellm.allow_dynamic_callback_disabling", True):
            with patch("litellm.proxy.proxy_server.premium_user", True):
                result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                    "langfuse", litellm_params, standard_callback_dynamic_params
                )
                assert result is True

    def test_default_admin_setting_allows_dynamic_callback_disabling(
        self, mock_request_headers
    ):
        """
        Test that when allow_dynamic_callback_disabling is not set,
        it defaults to True and allows dynamic callback disabling for premium users
        """
        mock_request_headers.return_value = {X_LITELLM_DISABLE_CALLBACKS: "langfuse"}
        litellm_params = {"proxy_server_request": {"url": "test"}}
        standard_callback_dynamic_params = StandardCallbackDynamicParams()

        # litellm.allow_dynamic_callback_disabling should default to True
        with patch("litellm.proxy.proxy_server.premium_user", True):
            result = EnterpriseCallbackControls.is_callback_disabled_dynamically(
                "langfuse", litellm_params, standard_callback_dynamic_params
            )
            assert result is True

    def test_non_premium_dynamic_callback_warning_uses_common_proxy_error(self, caplog):
        from litellm.proxy._types import CommonProxyErrors

        caplog.set_level("WARNING")
        with patch("litellm.allow_dynamic_callback_disabling", True):
            with patch("litellm.proxy.proxy_server.premium_user", False):
                assert (
                    EnterpriseCallbackControls._should_allow_dynamic_callback_disabling()
                    is False
                )
        assert CommonProxyErrors.not_premium_user.value in caplog.text
