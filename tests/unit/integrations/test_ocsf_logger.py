"""Tests for OCSFSecurityEventLogger.

Each test validates behavior directly observable from outside: which OCSF
class is emitted, which fields appear, and what is excluded.  No test
inspects internal helper names or implementation structure.
"""

import json
from collections.abc import Mapping
from typing import Any
from unittest.mock import patch

import pytest

from litellm.integrations.ocsf_logger import (
    OCSFSecurityEventLogger,
    _OCSF_CLASS_API_ACTIVITY,
    _OCSF_CLASS_AUTHENTICATION,
    _OCSF_CLASS_DETECTION_FINDING,
)
from litellm.types.utils import PROMPT_CARRYING_GUARDRAIL_FIELDS


def _make_base_payload(**overrides: object) -> dict[str, Any]:
    return {
        "id": "req-abc123",
        "trace_id": "trace-xyz",
        "status": "failure",
        "metadata": {
            "user_api_key_hash": "hash-of-key",
            "user_api_key_request_route": "/v1/chat/completions",
            "user_api_key_user_id": "user-1",
            "user_api_key_team_id": "team-a",
        },
        "requester_ip_address": "10.0.0.1",
        "user_agent": "test-agent/1.0",
        "endTime": 1700000000.0,
        "error_information": None,
        "guardrail_information": None,
        **overrides,  # type: ignore[arg-type]
    }


def _captured_events(logger: OCSFSecurityEventLogger, payload: dict[str, Any]) -> list[dict[str, Any]]:
    written: list[str] = []
    with patch("litellm.integrations.ocsf_logger.sys") as mock_sys:
        mock_sys.stdout.write = lambda s: written.append(s)
        mock_sys.stdout.flush = lambda: None
        logger._emit_events_for_payload(payload)  # type: ignore[arg-type]
    return [json.loads(line) for line in written if line.strip()]


class TestAuthFailure:
    def test_emits_authentication_class_for_401(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401", "error_class": "AuthenticationError"})
        events = _captured_events(logger, payload)
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_AUTHENTICATION

    def test_actor_carries_key_hash(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert events[0]["actor"]["session"]["credential_uid"] == "hash-of-key"

    def test_http_request_carries_route_and_user_agent(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert events[0]["http_request"]["url"]["path"] == "/v1/chat/completions"
        assert events[0]["http_request"]["user_agent"] == "test-agent/1.0"

    def test_src_endpoint_carries_ip(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert events[0]["src_endpoint"]["ip"] == "10.0.0.1"

    def test_metadata_carries_correlation_and_uid(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert events[0]["metadata"]["uid"] == "req-abc123"
        assert events[0]["metadata"]["correlation_uid"] == "trace-xyz"

    def test_no_event_emitted_for_success_status(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(status="success", error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert events == []

    def test_401_does_not_emit_detection_finding(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        events = _captured_events(logger, payload)
        assert all(e["class_uid"] != _OCSF_CLASS_DETECTION_FINDING for e in events)


class TestDetectionFinding:
    def _guardrail_info(self, status: str = "guardrail_intervened", **extra: object) -> dict[str, Any]:
        return {
            "guardrail_name": "pii-filter",
            "guardrail_id": "gd-001",
            "guardrail_provider": "presidio",
            "guardrail_status": status,
            "risk_score": 8.5,
            "confidence_score": 0.97,
            "violation_categories": ["CREDIT_CARD", "SSN"],
            "masked_entity_count": {"CREDIT_CARD": 1, "SSN": 2},
            **extra,
        }

    def test_emits_detection_finding_for_intervened_guardrail(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(guardrail_information=[self._guardrail_info("guardrail_intervened")])
        events = _captured_events(logger, payload)
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_DETECTION_FINDING

    def test_emits_detection_finding_for_flagged_guardrail(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(guardrail_information=[self._guardrail_info("guardrail_flagged")])
        events = _captured_events(logger, payload)
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_DETECTION_FINDING

    def test_no_event_for_success_guardrail(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(guardrail_information=[self._guardrail_info("success")])
        events = _captured_events(logger, payload)
        assert events == []

    def test_one_event_per_flagged_guardrail(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            guardrail_information=[
                self._guardrail_info("guardrail_intervened"),
                self._guardrail_info("guardrail_flagged"),
            ]
        )
        events = _captured_events(logger, payload)
        assert len(events) == 2
        assert all(e["class_uid"] == _OCSF_CLASS_DETECTION_FINDING for e in events)

    def test_finding_carries_guardrail_name_and_id(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(guardrail_information=[self._guardrail_info()])
        events = _captured_events(logger, payload)
        finding = events[0]["finding"]
        assert finding["guardrail_name"] == "pii-filter"
        assert finding["guardrail_id"] == "gd-001"

    def test_finding_carries_risk_score_and_violation_categories(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(guardrail_information=[self._guardrail_info()])
        events = _captured_events(logger, payload)
        finding = events[0]["finding"]
        assert finding["risk_score"] == 8.5
        assert "CREDIT_CARD" in finding["violation_categories"]

    def test_prompt_carrying_fields_are_excluded_from_finding(self) -> None:
        """guardrail_request, guardrail_response, match_details, classification must not appear."""
        logger = OCSFSecurityEventLogger()
        info = self._guardrail_info()
        for field in PROMPT_CARRYING_GUARDRAIL_FIELDS:
            info[field] = "sensitive prompt content"  # type: ignore[literal-required]
        payload = _make_base_payload(guardrail_information=[info])
        events = _captured_events(logger, payload)
        finding = events[0].get("finding", {})
        for field in PROMPT_CARRYING_GUARDRAIL_FIELDS:
            assert field not in finding, f"prompt-carrying field {field!r} must not appear in OCSF output"

    def test_mixed_guardrail_list_only_emits_flagged_ones(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            guardrail_information=[
                self._guardrail_info("success"),
                self._guardrail_info("guardrail_intervened"),
                self._guardrail_info("not_run"),
            ]
        )
        events = _captured_events(logger, payload)
        assert len(events) == 1

    def test_no_messages_or_response_text_in_output(self) -> None:
        """The emitted JSON must not echo back any prompt or response text."""
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            messages=[{"role": "user", "content": "top secret prompt"}],
            response="top secret response",
            guardrail_information=[self._guardrail_info()],
        )
        events = _captured_events(logger, payload)
        raw = json.dumps(events[0])
        assert "top secret" not in raw


class TestAPIActivity:
    def test_emits_api_activity_for_429(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            error_information={
                "error_code": "429",
                "error_rate_limit_type": "tokens",
                "error_rate_limit_category": "vendor_rate_limit",
            }
        )
        events = _captured_events(logger, payload)
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_API_ACTIVITY

    def test_emits_api_activity_for_422(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            error_information={
                "error_code": "422",
                "error_budget_entity_type": "team",
                "error_budget_entity_id": "team-a",
            }
        )
        events = _captured_events(logger, payload)
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_API_ACTIVITY

    def test_rate_limit_fields_propagated(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            error_information={
                "error_code": "429",
                "error_rate_limit_type": "requests",
                "error_rate_limit_category": "litellm_rate_limit",
            }
        )
        events = _captured_events(logger, payload)
        assert events[0]["rate_limit_type"] == "requests"
        assert events[0]["rate_limit_category"] == "litellm_rate_limit"

    def test_budget_fields_propagated(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(
            error_information={
                "error_code": "422",
                "error_budget_entity_type": "user",
                "error_budget_entity_id": "user-99",
            }
        )
        events = _captured_events(logger, payload)
        assert events[0]["budget_entity_type"] == "user"
        assert events[0]["budget_entity_id"] == "user-99"

    def test_no_event_for_500_error(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "500"})
        events = _captured_events(logger, payload)
        assert events == []


class TestFileOutput:
    def test_writes_to_file_when_configured(self, tmp_path: Any) -> None:
        log_file = str(tmp_path / "ocsf.jsonl")
        logger = OCSFSecurityEventLogger()
        logger._log_file = log_file  # type: ignore[misc]  # override Final for test injection
        payload = _make_base_payload(error_information={"error_code": "401"})
        logger._emit_events_for_payload(payload)  # type: ignore[arg-type]
        with open(log_file, encoding="utf-8") as fh:
            lines = [l for l in fh.readlines() if l.strip()]
        assert len(lines) == 1
        event = json.loads(lines[0])
        assert event["class_uid"] == _OCSF_CLASS_AUTHENTICATION


class TestAsyncLogFailureEvent:
    @pytest.mark.asyncio
    async def test_async_hook_emits_event(self) -> None:
        logger = OCSFSecurityEventLogger()
        payload = _make_base_payload(error_information={"error_code": "401"})
        kwargs: dict[str, Any] = {"standard_logging_object": payload}
        written: list[str] = []
        with patch("litellm.integrations.ocsf_logger.sys") as mock_sys:
            mock_sys.stdout.write = lambda s: written.append(s)
            mock_sys.stdout.flush = lambda: None
            await logger.async_log_failure_event(kwargs, None, None, None)
        events = [json.loads(line) for line in written if line.strip()]
        assert len(events) == 1
        assert events[0]["class_uid"] == _OCSF_CLASS_AUTHENTICATION

    @pytest.mark.asyncio
    async def test_async_hook_ignores_missing_standard_logging_object(self) -> None:
        logger = OCSFSecurityEventLogger()
        written: list[str] = []
        with patch("litellm.integrations.ocsf_logger.sys") as mock_sys:
            mock_sys.stdout.write = lambda s: written.append(s)
            mock_sys.stdout.flush = lambda: None
            await logger.async_log_failure_event({}, None, None, None)
        assert written == []
