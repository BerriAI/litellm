from typing import Final, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from typing_extensions import Self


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
    # At least 5 minutes so the job lock (interval - 1s) covers the read budget, the writes, and one roster transaction.
    interval_minutes: float = Field(default=30, ge=5, allow_inf_nan=False)
    dry_run: bool = False
    allow_empty_groups: bool = False
    bind_dn: str | None = None
    bind_password: SecretStr | None = None
    ca_cert_path: str | None = None
    start_tls: bool = False
    timeout_seconds: int = Field(default=30, ge=1, le=120)
    provision_users: bool = False
    user_id_attribute: str | None = None
    user_email_attribute: str | None = None
    provision_filter: str | None = None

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

    @field_validator("user_id_attribute", "user_email_attribute")
    @classmethod
    def validate_optional_attribute(cls, value: str | None) -> str | None:
        return None if value is None else cls.validate_attribute(value)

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

    @model_validator(mode="after")
    def validate_provisioning(self) -> Self:
        if not self.provision_users:
            if (self.user_id_attribute, self.user_email_attribute, self.provision_filter) != (None, None, None):
                raise ValueError("user_id_attribute, user_email_attribute and provision_filter require provision_users")
            return self
        if self.litellm_match_field != "user_id" and self.user_id_attribute is None:
            raise ValueError("provision_users requires user_id_attribute unless litellm_match_field is user_id")
        mapped: Final = {"user_id": self.user_id_attribute, "user_email": self.user_email_attribute}.get(
            self.litellm_match_field
        )
        if mapped is not None and mapped.lower() != self.user_match_attribute.lower():
            raise ValueError(
                f"provision_users fills {self.litellm_match_field} from user_match_attribute, "
                f"so {self.litellm_match_field}_attribute must be unset or equal to it"
            )
        return self
