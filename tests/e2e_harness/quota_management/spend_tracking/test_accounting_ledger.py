from types import MappingProxyType
from typing import Final

import pytest
from accounting_ledger import (
    Account,
    Accounts,
    Charge,
    Daily,
    Delivery,
    DetailedLog,
    Totals,
    daily_totals,
    delivery_problems,
    log_problems,
    settled,
    totals_problems,
)
from spend_e2e_client import DailySpendMetrics, DailySpendPage, DailySpendRow

ACCOUNTS: Final = Accounts(
    team_id="team",
    owner=Account(key="sk-owner", token="owner-hash", user_id="owner"),
    control=Account(key="sk-control", token="control-hash", user_id="control"),
    unrelated_team_id="unrelated-team",
)
FIRST: Final = Charge(request_id="first", prompt_tokens=10, completion_tokens=20, spend=0.002)
SECOND: Final = Charge(request_id="second", prompt_tokens=12, completion_tokens=30, spend=0.003)
CHARGES: Final = (FIRST, SECOND)
REQUEST_IDS: Final = frozenset(charge.request_id for charge in CHARGES)


def _delivery(charge: Charge, *, state: str = "applied", spend: float | None = None) -> Delivery:
    return Delivery.model_validate(
        {
            "request_id": charge.request_id,
            "state": state,
            "spend": charge.spend if spend is None else spend,
            "api_key": ACCOUNTS.owner.token,
            "user": ACCOUNTS.owner.user_id,
            "team_id": ACCOUNTS.team_id,
        }
    )


def _log(charge: Charge) -> DetailedLog:
    return DetailedLog(
        request_id=charge.request_id,
        api_key=ACCOUNTS.owner.token,
        user=ACCOUNTS.owner.user_id,
        team_id=ACCOUNTS.team_id,
        spend=charge.spend,
        prompt_tokens=charge.prompt_tokens,
        completion_tokens=charge.completion_tokens,
    )


APPLIED: Final = (_delivery(FIRST), _delivery(SECOND))
LOGGED: Final = (_log(FIRST), _log(SECOND))


class TestSettled:
    def test_waits_for_a_response_without_a_delivery(self) -> None:
        assert not settled(APPLIED[:1], REQUEST_IDS)

    def test_waits_while_any_delivery_is_pending(self) -> None:
        assert not settled((APPLIED[0], _delivery(SECOND, state="pending")), REQUEST_IDS)

    def test_stops_waiting_once_every_delivery_is_applied_or_parked(self) -> None:
        assert settled(APPLIED, REQUEST_IDS)
        assert settled((APPLIED[0], _delivery(SECOND, state="parked")), REQUEST_IDS)


class TestDeliveryProblems:
    def test_one_applied_delivery_per_response_at_its_charge_has_none(self) -> None:
        assert delivery_problems(APPLIED, CHARGES, ACCOUNTS) == ()

    @pytest.mark.parametrize(
        ("deliveries", "reported"),
        [
            pytest.param(APPLIED[:1], "second has 0 accounting deliveries", id="dropped"),
            pytest.param((*APPLIED, _delivery(FIRST)), "first has 2 accounting deliveries", id="applied_twice"),
            pytest.param((APPLIED[0], _delivery(SECOND, state="pending")), "second delivery is pending", id="pending"),
            pytest.param((APPLIED[0], _delivery(SECOND, state="parked")), "second delivery is parked", id="parked"),
            pytest.param(
                (APPLIED[0], _delivery(SECOND, spend=SECOND.spend * 2)), "second delivered 0.006", id="wrong_amount"
            ),
            pytest.param(
                (*APPLIED, _delivery(Charge("other", 1, 1, 0.001))), "delivery other matches no response", id="foreign"
            ),
            pytest.param(
                (APPLIED[0].model_copy(update={"api_key": ACCOUNTS.control.token}), APPLIED[1]),
                "delivery first has api_key 'control-hash'",
                id="control_key",
            ),
            pytest.param(
                (APPLIED[0], APPLIED[1].model_copy(update={"user": None})),
                "delivery second has user None",
                id="no_user",
            ),
            pytest.param(
                (APPLIED[0].model_copy(update={"team_id": ACCOUNTS.unrelated_team_id}), APPLIED[1]),
                "delivery first has team_id 'unrelated-team'",
                id="unrelated_team",
            ),
        ],
    )
    def test_reports_a_broken_delivery(self, deliveries: tuple[Delivery, ...], reported: str) -> None:
        problems: Final = delivery_problems(deliveries, CHARGES, ACCOUNTS)
        assert any(reported in problem for problem in problems), problems


class TestLogProblems:
    def test_one_owned_row_per_response_has_none(self) -> None:
        assert log_problems(LOGGED, CHARGES, ACCOUNTS, logging_enabled=True) == ()

    def test_no_rows_with_logging_disabled_has_none(self) -> None:
        assert log_problems((), CHARGES, ACCOUNTS, logging_enabled=False) == ()

    def test_any_row_with_logging_disabled_is_reported(self) -> None:
        problems: Final = log_problems(LOGGED[:1], CHARGES, ACCOUNTS, logging_enabled=False)
        assert problems == ("detailed log first was written with detailed logging disabled",)

    @pytest.mark.parametrize(
        ("logs", "reported"),
        [
            pytest.param(LOGGED[:1], "second has 0 detailed logs", id="dropped"),
            pytest.param((*LOGGED, LOGGED[0]), "first has 2 detailed logs", id="duplicated"),
            pytest.param(
                (LOGGED[0].model_copy(update={"api_key": ACCOUNTS.control.token}), LOGGED[1]),
                "first has api_key 'control-hash'",
                id="control_key",
            ),
            pytest.param(
                (LOGGED[0].model_copy(update={"user": ACCOUNTS.control.user_id}), LOGGED[1]),
                "first has user 'control'",
                id="control_user",
            ),
            pytest.param(
                (LOGGED[0].model_copy(update={"team_id": None}), LOGGED[1]), "first has team_id None", id="no_team"
            ),
            pytest.param(
                (LOGGED[0], LOGGED[1].model_copy(update={"completion_tokens": 29})),
                "second has completion_tokens 29",
                id="tokens",
            ),
            pytest.param((LOGGED[0], LOGGED[1].model_copy(update={"spend": 0.0})), "second spend 0.0", id="unpriced"),
            pytest.param(
                (*LOGGED, LOGGED[0].model_copy(update={"request_id": "other"})),
                "detailed log other matches no response",
                id="foreign",
            ),
        ],
    )
    def test_reports_a_wrong_detailed_log(self, logs: tuple[DetailedLog, ...], reported: str) -> None:
        problems: Final = log_problems(logs, CHARGES, ACCOUNTS, logging_enabled=True)
        assert any(reported in problem for problem in problems), problems


CHARGED_DAILY: Final = Daily(spend=0.005, prompt_tokens=22, completion_tokens=50, api_requests=2, successful_requests=2)
BEFORE: Final = Totals(
    key=1.0,
    user=2.0,
    team=3.0,
    user_daily=Daily(spend=0.5, prompt_tokens=5, completion_tokens=6, api_requests=1, successful_requests=1),
    team_daily=Daily(),
    control_key=0.25,
    control_user=0.75,
    control_user_daily=Daily(spend=0.1, prompt_tokens=1, completion_tokens=1, api_requests=1, successful_requests=1),
    unrelated_team=0.5,
    unrelated_team_daily=Daily(spend=0.5, prompt_tokens=4, completion_tokens=4, api_requests=1, successful_requests=1),
)
AFTER: Final = BEFORE.model_copy(
    update={
        "key": 1.005,
        "user": 2.005,
        "team": 3.005,
        "user_daily": Daily(spend=0.505, prompt_tokens=27, completion_tokens=56, api_requests=3, successful_requests=3),
        "team_daily": CHARGED_DAILY,
    }
)


class TestTotalsProblems:
    def test_owner_totals_rising_by_the_summed_charges_from_their_baseline_has_none(self) -> None:
        assert totals_problems(BEFORE, AFTER, CHARGES) == ()

    @pytest.mark.parametrize(
        ("changed", "reported"),
        [
            pytest.param(MappingProxyType({"key": 1.002}), "owner key spend rose by", id="one_charge_dropped"),
            pytest.param(MappingProxyType({"user": 2.01}), "owner user spend rose by", id="applied_twice"),
            pytest.param(MappingProxyType({"team": 3.0}), "team spend rose by", id="team_not_charged"),
            pytest.param(MappingProxyType({"control_key": 0.255}), "control key spend rose by", id="wrong_key"),
            pytest.param(MappingProxyType({"control_user": 0.755}), "control user spend rose by", id="wrong_user"),
            pytest.param(
                MappingProxyType({"team_daily": CHARGED_DAILY.model_copy(update={"api_requests": 1})}),
                "team daily rose by",
                id="daily_request_dropped",
            ),
            pytest.param(
                MappingProxyType({"team_daily": CHARGED_DAILY.model_copy(update={"prompt_tokens": 21})}),
                "team daily rose by",
                id="daily_tokens",
            ),
            pytest.param(
                MappingProxyType({"control_user_daily": AFTER.user_daily}),
                "control user daily rose by",
                id="daily_wrong_user",
            ),
            pytest.param(MappingProxyType({"unrelated_team": 0.505}), "unrelated team spend rose by", id="team_fanout"),
            pytest.param(
                MappingProxyType(
                    {"unrelated_team_daily": BEFORE.unrelated_team_daily.model_copy(update={"api_requests": 3})}
                ),
                "unrelated team daily rose by",
                id="daily_team_fanout",
            ),
        ],
    )
    def test_reports_a_total_off_the_summed_charges(
        self, changed: MappingProxyType[str, object], reported: str
    ) -> None:
        problems: Final = totals_problems(BEFORE, AFTER.model_copy(update=changed), CHARGES)
        assert any(reported in problem for problem in problems), problems

    def test_accounting_that_never_applied_reports_every_owner_total(self) -> None:
        problems: Final = totals_problems(BEFORE, BEFORE, CHARGES)
        assert len(problems) == 5, problems


class TestDailyTotals:
    def test_sums_the_days_a_request_window_spans(self) -> None:
        days: Final = (
            DailySpendMetrics(
                spend=0.25, prompt_tokens=10, completion_tokens=20, api_requests=1, successful_requests=1
            ),
            DailySpendMetrics(spend=0.5, prompt_tokens=12, completion_tokens=30, api_requests=2, successful_requests=1),
        )
        page: Final = DailySpendPage(results=tuple(DailySpendRow(metrics=day) for day in days))
        assert daily_totals(page) == Daily(
            spend=0.75, prompt_tokens=22, completion_tokens=50, api_requests=3, successful_requests=2
        )

    def test_no_days_is_zero(self) -> None:
        assert daily_totals(DailySpendPage()) == Daily()
