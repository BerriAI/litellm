from collections.abc import Mapping
from datetime import datetime, timezone
from itertools import chain
from typing import Final, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from typing_extensions import Self

POSIX_WEEKDAY_NAMES: Final[tuple[str, ...]] = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
POSIX_WEEKDAY_NUMBERS: Final[Mapping[str, int]] = {name: index for index, name in enumerate(POSIX_WEEKDAY_NAMES)}


class CronScheduleTrigger(Protocol):
    def get_next_fire_time(self, previous_fire_time: datetime | None, now: datetime) -> datetime | None: ...


def _parse_posix_weekday(token: str, *, allow_sunday_seven: bool) -> int:
    lower: Final = token.lower()
    if lower in POSIX_WEEKDAY_NUMBERS:
        return 7 if allow_sunday_seven and lower == "sun" else POSIX_WEEKDAY_NUMBERS[lower]
    if token.isascii() and token.isdigit():
        number: Final = int(token)
        if 0 <= number <= 7:
            return number
    raise ValueError(f"Invalid day_of_week value: {token!r}")


def _parse_posix_weekday_numbers(base: str, *, step: int, has_step: bool) -> tuple[int, ...] | range:
    if base == "*":
        return range(0, 7, step)
    if "-" in base:
        bounds: Final = base.split("-")
        if len(bounds) != 2:
            raise ValueError(f"Invalid day_of_week range: {base!r}")
        start: Final = _parse_posix_weekday(bounds[0], allow_sunday_seven=False)
        end: Final = _parse_posix_weekday(bounds[1], allow_sunday_seven=start != 0)
        if start > end:
            raise ValueError(f"Invalid day_of_week range: {base!r}")
        return range(start, end + 1, step)
    single: Final = _parse_posix_weekday(base, allow_sunday_seven=False)
    return range(single, max(7, single + 1), step) if has_step else (single % 7,)


def _parse_posix_weekday_part(part: str) -> tuple[str, ...]:
    pieces: Final = part.split("/")
    if len(pieces) > 2:
        raise ValueError(f"Invalid day_of_week expression: {part!r}")
    has_step: Final = len(pieces) == 2
    if has_step and (not (pieces[1].isascii() and pieces[1].isdigit()) or int(pieces[1]) <= 0):
        raise ValueError(f"Invalid day_of_week step: {part!r}")
    step: Final = int(pieces[1]) if has_step else 1
    days: Final = _parse_posix_weekday_numbers(pieces[0], step=step, has_step=has_step)
    return tuple(POSIX_WEEKDAY_NAMES[day % 7] for day in days)


def _posix_day_of_week_to_apscheduler(field: str) -> str:
    if field == "*":
        return "*"
    names: Final = chain.from_iterable(_parse_posix_weekday_part(part) for part in field.split(","))
    return ",".join(dict.fromkeys(names))


def ldap_cron_trigger(expression: str) -> CronScheduleTrigger:
    from apscheduler.triggers import (
        cron,  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # apscheduler ships no type stubs
    )

    fields: Final = expression.split()
    if len(fields) != 5:
        raise ValueError(f"Wrong number of fields; got {len(fields)}, expected 5")
    normalized: Final = " ".join((*fields[:4], _posix_day_of_week_to_apscheduler(fields[4])))
    return cron.CronTrigger.from_crontab(normalized, timezone=timezone.utc)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # apscheduler is untyped


class LDAPSyncSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    server_url: str = ""
    group_search_base: str = ""
    group_filter: str = ""
    user_search_base: str = ""
    group_id_attribute: str = "cn"
    group_name_attribute: str = "cn"
    member_attribute: str = "member"
    member_lookup_attribute: str = "uid"
    user_match_attribute: str = "mail"
    litellm_match_field: Literal["user_email", "user_id", "sso_user_id"] = "user_email"
    schedule: str = "*/30 * * * *"
    max_run_seconds: int = Field(default=600, ge=1, le=86400)
    dry_run: bool = False
    allow_empty_groups: bool = False
    disabled_user_filter: str | None = None
    bind_dn: str | None = None
    bind_password: SecretStr | None = None
    ca_cert_path: str | None = None
    start_tls: bool = False
    timeout_seconds: int = Field(default=30, ge=1, le=120)

    @field_validator("schedule")
    @classmethod
    def validate_schedule(cls, value: str) -> str:
        try:
            trigger: Final = ldap_cron_trigger(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"schedule must be a valid 5-field UTC crontab expression: {exc}") from exc
        if trigger.get_next_fire_time(None, datetime(2026, 1, 1, tzinfo=timezone.utc)) is None:
            raise ValueError("schedule never fires")
        return value

    @field_validator("server_url")
    @classmethod
    def validate_server_url(cls, value: str) -> str:
        parsed: Final = urlsplit(value)
        if parsed.scheme not in {"ldap", "ldaps"} or not parsed.hostname:
            raise ValueError("server_url must be an ldap:// or ldaps:// server URL")
        has_userinfo: Final = parsed.username or parsed.password
        has_query_or_fragment: Final = parsed.query or parsed.fragment
        if has_userinfo or has_query_or_fragment or parsed.path not in {"", "/"}:
            raise ValueError("server_url must contain only the LDAP host and optional port")
        _ = parsed.port
        return value

    @field_validator(
        "group_id_attribute",
        "group_name_attribute",
        "member_attribute",
        "member_lookup_attribute",
        "user_match_attribute",
    )
    @classmethod
    def validate_attribute(cls, value: str) -> str:
        if not value or not value[0].isalpha() or not all(char.isalnum() or char == "-" for char in value):
            raise ValueError("LDAP attributes must be plain attribute names")
        return value

    @field_validator("disabled_user_filter")
    @classmethod
    def validate_disabled_user_filter(cls, value: str | None) -> str | None:
        if value is not None and not (value.startswith("(") and value.endswith(")")):
            raise ValueError("disabled_user_filter must be a parenthesized LDAP filter")
        return value

    @model_validator(mode="after")
    def validate_bind(self) -> Self:
        if self.enabled and not all(
            (self.server_url, self.group_search_base, self.group_filter, self.user_search_base)
        ):
            raise ValueError(
                "Enabled LDAP sync requires server_url, group_search_base, group_filter and user_search_base"
            )
        if bool(self.bind_dn) != bool(self.bind_password):
            raise ValueError("bind_dn and bind_password must be configured together")
        requires_tls: Final = self.enabled or bool(self.bind_dn)
        if requires_tls and urlsplit(self.server_url).scheme == "ldap" and not self.start_tls:
            raise ValueError("LDAP sync and service-account binds require TLS: use ldaps:// or start_tls: true")
        return self
