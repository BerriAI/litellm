"""Adapt repository write arguments to the table doubles supplied by caller tests."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final


@dataclass(frozen=True, slots=True)
class Write:
    action: str
    where: tuple[str, ...] = ()
    create: tuple[str, ...] = ()
    update: tuple[str, ...] = ()
    conflict: tuple[str, ...] = ()
    reuse: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    compound: str = ""
    writer: bool = False
    if_absent: bool = False

    async def answer(self, client: object, table: str, *args: object) -> object:
        from prisma import Base64
        from prisma.errors import UniqueViolationError

        values: Final = iter(args)

        def entries(keys: tuple[str, ...]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key in keys:
                field, _, modifier = key.partition(".")
                value: Final = None if modifier == "null" else next(values)
                if modifier == "bytes":
                    result[field] = Base64.encode(value)
                elif modifier and modifier != "null":
                    result[field] = {modifier: value}
                else:
                    result[field] = value
            return result

        fields: Final = entries(self.where)
        create: Final = entries(self.create)
        update: Final = {**entries(self.update), **{key: create[key] for key in self.reuse}}
        where: Final = {key: create[key] for key in self.conflict} if self.conflict else fields
        condition: Final = {self.compound: where} if self.compound else where
        payload: Final = {"create": create, "update": update} if self.conflict else create or update
        options: Final = {
            **({"where": condition} if condition else {}),
            **({"data": payload} if payload else {}),
            **({"include": dict.fromkeys(self.include, True)} if self.include else {}),
        }
        database: Final = getattr(client, "writer_db" if self.writer else "db")
        try:
            result: Final = await getattr(getattr(database, table), self.action)(**options)
        except UniqueViolationError:
            if self.if_absent:
                return None
            raise
        if self.if_absent and result is None:
            return True
        return result


WRITES: Final[Mapping[tuple[str, str], Write]] = MappingProxyType(
    {
        ("litellm_teammembership", "delete_rows_by_user_id_in"): Write("delete_many", where=("user_id.in",)),
        ("litellm_organizationmembership", "delete_rows_by_user_id_in"): Write("delete_many", where=("user_id.in",)),
        ("litellm_usertable", "delete_rows_by_user_id_in"): Write("delete_many", where=("user_id.in",)),
        ("litellm_teamtable", "delete_rows_by_team_id_in"): Write("delete_many", where=("team_id.in",)),
        ("litellm_teammembership", "delete_rows_by_team_id_in"): Write("delete_many", where=("team_id.in",)),
        ("litellm_verificationtoken", "delete_rows_by_token_in"): Write("delete_many", where=("token.in",)),
        ("litellm_verificationtoken", "delete_rows_by_token"): Write("delete_many", where=("token",)),
        ("litellm_alert", "set_alert_status"): Write(
            "update", where=("id",), update=("status", "updated_by"), writer=True
        ),
        ("litellm_artifacttable", "delete_by_artifact_id"): Write("delete", where=("artifact_id",), writer=True),
        ("litellm_budgettable", "delete_by_budget_id"): Write("delete", where=("budget_id",)),
        ("litellm_cacheconfig", "upsert_id_and_cache_settings_with_replacement"): Write(
            "upsert", create=("id", "cache_settings"), update=("cache_settings",), conflict=("id",)
        ),
        ("litellm_claudecodeplugintable", "delete_by_name"): Write("delete", where=("name",)),
        ("litellm_claudecodeplugintable", "update_enabled_and_updated_at_by_name"): Write(
            "update", where=("name",), update=("enabled", "updated_at")
        ),
        ("litellm_claudecodeplugintable", "update_rows_manifest_json_and_updated_at_by_id_and_updated_at"): Write(
            "update_many", where=("id", "updated_at"), update=("manifest_json", "updated_at"), writer=True
        ),
        ("litellm_config", "advance_reload_revision"): Write(
            "upsert",
            create=("param_name", "last_run_at", "reload_revision"),
            update=("reload_revision.increment",),
            conflict=("param_name",),
            reuse=("last_run_at",),
        ),
        ("litellm_config", "claim_reload_if_unchanged"): Write(
            "update_many", where=("param_name", "last_run_at", "param_value.equals"), update=("last_run_at",)
        ),
        ("litellm_config", "delete_by_param_name"): Write("delete", where=("param_name",)),
        ("litellm_config", "insert_if_absent"): Write(
            "create", create=("param_name", "param_value"), writer=True, if_absent=True
        ),
        ("litellm_config", "update_param_value_by_param_name"): Write(
            "update", where=("param_name",), update=("param_value",)
        ),
        ("litellm_config", "update_rows_last_run_at_by_param_name"): Write(
            "update_many", where=("param_name",), update=("last_run_at",)
        ),
        ("litellm_config", "update_rows_param_value_by_param_name"): Write(
            "update_many", where=("param_name",), update=("param_value",)
        ),
        ("litellm_config", "upsert_setting"): Write(
            "upsert", create=("param_name", "param_value"), conflict=("param_name",), reuse=("param_value",)
        ),
        ("litellm_config", "upsert_setting_with_replacement"): Write(
            "upsert", create=("param_name", "param_value"), update=("param_value",), conflict=("param_name",)
        ),
        ("litellm_configoverrides", "delete_by_config_type"): Write("delete", where=("config_type",)),
        ("litellm_configoverrides", "upsert_config_type_and_config_value"): Write(
            "upsert", create=("config_type", "config_value"), conflict=("config_type",), reuse=("config_value",)
        ),
        ("litellm_deprecatedverificationtoken", "delete_rows_by_revoke_at_lt"): Write(
            "delete_many", where=("revoke_at.lt",)
        ),
        ("litellm_endusertable", "delete_rows_by_user_id_in"): Write("delete_many", where=("user_id.in",)),
        ("litellm_endusertable", "upsert_user_id_and_blocked"): Write(
            "upsert", create=("user_id", "blocked"), conflict=("user_id",), reuse=("blocked",)
        ),
        ("litellm_guardrailstable", "delete_by_guardrail_id"): Write("delete", where=("guardrail_id",)),
        ("litellm_guardrailstable", "update_rows_litellm_params_by_guardrail_id_and_updated_at"): Write(
            "update_many", where=("guardrail_id", "updated_at"), update=("litellm_params",)
        ),
        ("litellm_invitationlink", "delete_by_id"): Write("delete", where=("id",)),
        ("litellm_jwtkeymapping", "delete_by_id"): Write("delete", where=("id",)),
        ("litellm_managedfilecontenttable", "delete_by_id"): Write("delete", where=("id",)),
        ("litellm_managedfilecontenttable", "insert_record"): Write("create", create=("content.bytes",)),
        ("litellm_managedfiletable", "delete_by_unified_file_id"): Write("delete", where=("unified_file_id",)),
        ("litellm_managedfiletable", "delete_rows_by_unified_file_id_in"): Write(
            "delete_many", where=("unified_file_id.in",)
        ),
        ("litellm_managedobjecttable", "set_batch_status_if_unprocessed"): Write(
            "update_many", where=("id", "batch_processed"), update=("batch_processed", "status", "file_object")
        ),
        ("litellm_managedobjecttable", "touch_object"): Write(
            "update_many", where=("unified_object_id",), update=("updated_by",)
        ),
        ("litellm_managedobjecttable", "update_container_owner"): Write(
            "update", where=("model_object_id",), update=("unified_object_id", "file_object", "updated_by")
        ),
        ("litellm_managedobjecttable", "update_file_object"): Write(
            "update", where=("unified_object_id",), update=("file_object", "updated_by")
        ),
        ("litellm_managedobjecttable", "update_rows_model_object_id_by_id"): Write(
            "update_many", where=("id",), update=("model_object_id",)
        ),
        ("litellm_managedobjecttable", "update_rows_status_by_id_and_status"): Write(
            "update_many", where=("id", "status"), update=("status",)
        ),
        ("litellm_managedobjecttable", "update_rows_status_by_id_and_status_in"): Write(
            "update_many", where=("id", "status.in"), update=("status",)
        ),
        ("litellm_managedobjecttable", "update_rows_status_by_id_in"): Write(
            "update_many", where=("id.in",), update=("status",)
        ),
        ("litellm_managedobjecttable", "update_status_and_file_object_by_id"): Write(
            "update", where=("id",), update=("status", "file_object")
        ),
        ("litellm_managedvectorstorestable", "delete_by_vector_store_id"): Write("delete", where=("vector_store_id",)),
        ("litellm_managedvectorstorestable", "update_vector_store_metadata_by_vector_store_id"): Write(
            "update", where=("vector_store_id",), update=("vector_store_metadata",)
        ),
        ("litellm_mcpserveroauthclient", "insert_if_absent"): Write(
            "create", create=("server_id", "credentials"), if_absent=True
        ),
        ("litellm_mcpserveroauthclient", "update_credentials_by_server_id"): Write(
            "update", where=("server_id",), update=("credentials",)
        ),
        ("litellm_mcpserveroauthclient", "upsert_server_id_and_credentials"): Write(
            "upsert", create=("server_id", "credentials"), conflict=("server_id",), reuse=("credentials",)
        ),
        ("litellm_mcpservertable", "assign_missing_oauth_flow"): Write(
            "update_many", where=("server_id.in", "oauth2_flow.null"), update=("oauth2_flow", "updated_by")
        ),
        ("litellm_mcpservertable", "set_issuer"): Write(
            "update", where=("server_id",), update=("issuer", "updated_by")
        ),
        ("litellm_mcptoolsettable", "delete_by_toolset_id"): Write("delete", where=("toolset_id",)),
        ("litellm_mcpusercredentials", "delete_by_user_id_and_server_id"): Write(
            "delete", where=("user_id", "server_id"), compound="user_id_server_id"
        ),
        ("litellm_mcpusercredentials", "delete_rows_by_server_id_and_user_id_in"): Write(
            "delete_many", where=("server_id", "user_id.in")
        ),
        ("litellm_mcpusercredentials", "delete_rows_by_user_id_and_server_id_and_credential_b64"): Write(
            "delete_many", where=("user_id", "server_id", "credential_b64")
        ),
        ("litellm_mcpusercredentials", "replace_credential_if_unchanged"): Write(
            "update_many", where=("user_id", "server_id", "credential_b64"), update=("credential_b64",)
        ),
        ("litellm_mcpusercredentials", "rotate_credential_if_unchanged"): Write(
            "update_many", where=("user_id", "server_id", "credential_b64"), update=("credential_b64", "updated_at")
        ),
        ("litellm_mcpusercredentials", "update_credential_b64_by_user_id_and_server_id"): Write(
            "update", where=("user_id", "server_id"), update=("credential_b64",), compound="user_id_server_id"
        ),
        ("litellm_mcpusercredentials", "upsert_user_id_and_server_id_and_credential_b64"): Write(
            "upsert",
            create=("user_id", "server_id", "credential_b64"),
            conflict=("user_id", "server_id"),
            reuse=("credential_b64",),
            compound="user_id_server_id",
        ),
        ("litellm_modeltable", "update_model_aliases_by_id"): Write("update", where=("id",), update=("model_aliases",)),
        ("litellm_objectpermissiontable", "delete_by_object_permission_id"): Write(
            "delete", where=("object_permission_id",)
        ),
        ("litellm_objectpermissiontable", "update_blocked_tools_by_object_permission_id"): Write(
            "update", where=("object_permission_id",), update=("blocked_tools",)
        ),
        ("litellm_organizationmembership", "delete_by_user_id_and_organization_id"): Write(
            "delete", where=("user_id", "organization_id"), compound="user_id_organization_id"
        ),
        ("litellm_organizationmembership", "update_budget_id_by_user_id_and_organization_id"): Write(
            "update", where=("user_id", "organization_id"), update=("budget_id",), compound="user_id_organization_id"
        ),
        ("litellm_organizationmembership", "update_user_role_by_user_id_and_organization_id"): Write(
            "update", where=("user_id", "organization_id"), update=("user_role",), compound="user_id_organization_id"
        ),
        ("litellm_organizationtable", "delete_by_organization_id"): Write(
            "delete", where=("organization_id",), include=("members", "teams", "litellm_budget_table")
        ),
        ("litellm_policyattachmenttable", "delete_by_attachment_id"): Write("delete", where=("attachment_id",)),
        ("litellm_policytable", "delete_by_policy_id"): Write("delete", where=("policy_id",)),
        ("litellm_policytable", "delete_rows_by_policy_name"): Write("delete_many", where=("policy_name",)),
        ("litellm_policytable", "promote_version"): Write(
            "update", where=("policy_id",), update=("version_status", "production_at", "updated_at", "updated_by")
        ),
        ("litellm_policytable", "publish_version"): Write(
            "update", where=("policy_id",), update=("version_status", "published_at", "updated_at", "updated_by")
        ),
        ("litellm_policytable", "retire_versions"): Write(
            "update_many",
            where=("policy_name", "version_status"),
            update=("version_status", "updated_at", "updated_by"),
        ),
        ("litellm_policytable", "update_rows_is_latest_by_policy_name"): Write(
            "update_many", where=("policy_name",), update=("is_latest",)
        ),
        ("litellm_projecttable", "delete_by_project_id"): Write("delete", where=("project_id",)),
        ("litellm_proxymodeltable", "delete_by_model_id"): Write("delete", where=("model_id",)),
        ("litellm_searchtoolstable", "delete_by_search_tool_id"): Write("delete", where=("search_tool_id",)),
        ("litellm_searchtoolstable", "insert_record"): Write(
            "create", create=("search_tool_name", "litellm_params", "search_tool_info", "created_at", "updated_at")
        ),
        ("litellm_searchtoolstable", "update_search_tool"): Write(
            "update",
            where=("search_tool_id",),
            update=("search_tool_name", "litellm_params", "search_tool_info", "updated_at"),
        ),
        ("litellm_skillstable", "delete_by_skill_id"): Write("delete", where=("skill_id",)),
        ("litellm_ssoconfig", "update_sso_settings_by_id"): Write("update", where=("id",), update=("sso_settings",)),
        ("litellm_ssoconfig", "upsert_id_and_sso_settings_with_replacement"): Write(
            "upsert", create=("id", "sso_settings"), update=("sso_settings",), conflict=("id",)
        ),
        ("litellm_ssoidentityassertion", "update_assertion_b64_by_user_id"): Write(
            "update", where=("user_id",), update=("assertion_b64",)
        ),
        ("litellm_ssoidentityassertion", "upsert_user_id_and_assertion_b64"): Write(
            "upsert", create=("user_id", "assertion_b64"), conflict=("user_id",), reuse=("assertion_b64",)
        ),
        ("litellm_tagtable", "delete_by_tag_name"): Write("delete", where=("tag_name",)),
        ("litellm_teammembership", "update_rows_budget_id_by_team_id"): Write(
            "update_many", where=("team_id", "budget_id.null"), update=("budget_id",)
        ),
        ("litellm_teamtable", "delete_by_team_id"): Write("delete", where=("team_id",)),
        ("litellm_teamtable", "update_members_by_team_id"): Write("update", where=("team_id",), update=("members",)),
        ("litellm_teamtable", "update_metadata_by_team_id"): Write(
            "update", where=("team_id",), update=("metadata",), include=("object_permission",)
        ),
        ("litellm_teamtable", "update_models_by_team_id"): Write(
            "update", where=("team_id",), update=("models",), include=("object_permission",)
        ),
        ("litellm_teamtable", "update_models_by_team_id_with_model_object_permission"): Write(
            "update", where=("team_id",), update=("models",), include=("litellm_model_table", "object_permission")
        ),
        ("litellm_teamtable", "update_rows_object_permission_id_by_team_id"): Write(
            "update_many", where=("team_id", "object_permission_id.null"), update=("object_permission_id",)
        ),
        ("litellm_teamtable", "update_team_member_permissions_by_team_id"): Write(
            "update", where=("team_id",), update=("team_member_permissions",)
        ),
        ("litellm_teamtable", "update_updated_at_by_team_id"): Write(
            "update", where=("team_id",), update=("updated_at",), include=("litellm_model_table", "object_permission")
        ),
        ("litellm_uisettings", "upsert_id_and_ui_settings_with_replacement"): Write(
            "upsert", create=("id", "ui_settings"), update=("ui_settings",), conflict=("id",)
        ),
        ("litellm_userprovidercredentials", "delete_rows_by_credential_name"): Write(
            "delete_many", where=("credential_name",), writer=True
        ),
        ("litellm_userprovidercredentials", "delete_rows_by_user_id_and_credential_name"): Write(
            "delete_many", where=("user_id", "credential_name"), writer=True
        ),
        ("litellm_userprovidercredentials", "delete_rows_by_user_id_and_credential_name_and_provider"): Write(
            "delete_many", where=("user_id", "credential_name", "provider"), writer=True
        ),
        ("litellm_userprovidercredentials", "upsert_user_credential"): Write(
            "upsert",
            create=("user_id", "credential_name", "provider", "credential_b64"),
            update=("credential_b64",),
            conflict=("user_id", "credential_name"),
            reuse=("provider",),
            compound="user_id_credential_name",
            writer=True,
        ),
        ("litellm_usertable", "update_password_by_user_id"): Write("update", where=("user_id",), update=("password",)),
        ("litellm_usertable", "update_rows_budget_reset_at_and_spend_by_user_id"): Write(
            "update_many", where=("user_id", "budget_reset_at.null"), update=("budget_reset_at", "spend")
        ),
        ("litellm_usertable", "update_rows_metadata_by_user_id"): Write(
            "update_many", where=("user_id",), update=("metadata",)
        ),
        ("litellm_usertable", "update_user_role_by_user_id"): Write(
            "update", where=("user_id",), update=("user_role",)
        ),
        ("litellm_verificationtoken", "delete_by_token"): Write("delete", where=("token",)),
        ("litellm_verificationtoken", "record_rotation"): Write(
            "update", where=("token",), update=("rotation_count", "last_rotation_at", "key_rotation_at")
        ),
        ("litellm_verificationtoken", "update_blocked_and_metadata_by_token"): Write(
            "update", where=("token",), update=("blocked", "metadata")
        ),
        ("litellm_verificationtoken", "update_rows_object_permission_id_by_token"): Write(
            "update_many", where=("token", "object_permission_id.null"), update=("object_permission_id",)
        ),
        ("litellm_verificationtoken", "update_spend_by_token"): Write("update", where=("token",), update=("spend",)),
    }
)
