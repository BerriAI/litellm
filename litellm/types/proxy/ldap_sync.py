from datetime import datetime, timezone
from typing import Final, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from typing_extensions import Self


class CronScheduleTrigger(Protocol):
    def get_next_fire_time(self, previous_fire_time: datetime | None, now: datetime) -> datetime | None: ...


def ldap_cron_trigger(expression: str) -> CronScheduleTrigger:
    from apscheduler.triggers import (
        cron,  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # apscheduler ships no type stubs
    )

    return cron.CronTrigger.from_crontab(expression, timezone=timezone.utc)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # apscheduler is untyped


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
