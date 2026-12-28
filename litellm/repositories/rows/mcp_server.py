from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustMcpServerRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerTable


class McpServerRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpServerRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def record_by_server_id(self, server_id: str, *, use_writer: bool = False) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await self._repository.record_by_server_id(
            server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_server_id_in(
            list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_submitted_at_set_by_submitted_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_submitted_at_set_by_submitted_at_desc_take(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_auth_type_and_oauth2_flow_null(
        self, auth_type: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_auth_type_and_oauth2_flow_null(
            auth_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_updated_by_and_auth_type_in(
        self, updated_by: str, auth_type_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_updated_by_and_auth_type_in(
            updated_by, list(auth_type_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def first_record_by_auth_type(
        self, auth_type: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await self._repository.first_record_by_auth_type(
            auth_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)

    async def assign_missing_oauth_flow(
        self, server_id_in: Sequence[str], oauth2_flow: str | None, updated_by: str | None
    ) -> int:
        return await self._repository.assign_missing_oauth_flow(list(server_id_in), oauth2_flow, updated_by)

    async def set_issuer(
        self, server_id: str, issuer: str | None, updated_by: str | None
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.set_issuer(server_id, issuer, updated_by)
        return rust_database.decode(LiteLLM_MCPServerTable, stored)

    async def stored_profiles(self, server_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.stored_profiles(list(server_ids))
        return rust_database.raw_rows(stored)

    async def account_profile_columns(self, server_ids: Sequence[str]) -> Sequence[tuple[str, str]]:
        return await self._repository.account_profile_columns(list(server_ids))

    async def stored_server_ids(self, server_ids: Sequence[str]) -> Sequence[str]:
        return await self._repository.stored_server_ids(list(server_ids))

    async def policy_fingerprint(
        self, key_hash: str | None, user_id: str | None, pinned_team_id: str | None, pinned_org_id: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.policy_fingerprint(key_hash, user_id, pinned_team_id, pinned_org_id)
        return rust_database.raw_rows(stored)

    async def matching_identifiers(
        self, identifiers: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.matching_identifiers(
            list(identifiers), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def servers_for_groups(
        self, groups: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.servers_for_groups(
            list(groups), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def lock_auth_profiles(self, server_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_auth_profiles(server_id)
        return rust_database.raw_rows(stored)

    async def save_auth_profiles(self, profiles: str, server_id: str) -> int:
        return await self._repository.save_auth_profiles(profiles, server_id)

    async def saved_servers(self, draft: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.saved_servers(
            draft, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def servers_by_status(self, status: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.servers_by_status(
            status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def servers_by_submitter(
        self, submitted_by: str, status: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.servers_by_submitter(
            submitted_by, status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def recent_draft(
        self, server_id: str, status: str, cutoff: datetime, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.recent_draft(
            server_id, status, rust_database.utc_instant(cutoff), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def change_server(self, server_id: str, changes: Mapping[str, object]) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.change_server(
            server_id,
            encode_fields(
                changes,
                (
                    "server_name",
                    "alias",
                    "description",
                    "instructions",
                    "url",
                    "spec_path",
                    "transport",
                    "auth_type",
                    "credentials",
                    "updated_at",
                    "updated_by",
                    "mcp_info",
                    "mcp_access_groups",
                    "allowed_tools",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "extra_headers",
                    "static_headers",
                    "env_vars",
                    "status",
                    "last_health_check",
                    "health_check_error",
                    "command",
                    "args",
                    "env",
                    "issuer",
                    "authorization_url",
                    "token_url",
                    "registration_url",
                    "oauth2_flow",
                    "oauth_identity_binding",
                    "token_exchange_endpoint",
                    "audience",
                    "subject_token_type",
                    "token_exchange_profile",
                    "allow_all_keys",
                    "available_on_public_internet",
                    "delegate_auth_to_upstream",
                    "oauth_passthrough",
                    "dcr_bridge",
                    "per_server_oauth_discovery",
                    "forward_client_meta",
                    "is_byok",
                    "byok_description",
                    "byok_api_key_help_url",
                    "source_url",
                    "timeout",
                    "max_concurrent_requests",
                    "rpm",
                    "events",
                    "approval_status",
                    "submitted_by",
                    "submitted_at",
                    "reviewed_at",
                    "review_notes",
                ),
                (
                    "credentials",
                    "mcp_info",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "static_headers",
                    "env_vars",
                    "env",
                    "oauth_identity_binding",
                    "events",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_MCPServerTable, stored)

    async def remove_server(self, server_id: str) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.remove_server(server_id)
        return rust_database.decode(LiteLLM_MCPServerTable, stored)

    async def lock_server(self, server_id: str) -> None:
        await self._repository.lock_server(server_id)

    async def lock_server_identifier(self, lock_id: int) -> None:
        await self._repository.lock_server_identifier(lock_id)

    async def identifier_conflict(
        self, draft: str, exclude: str | None, identifier: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.identifier_conflict(
            draft, exclude, identifier, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerTable, stored)

    async def change_matching_revision(
        self, server_id: str, changes: Mapping[str, object], expected_at: datetime
    ) -> int:
        return await self._repository.change_matching_revision(
            server_id,
            encode_fields(
                changes,
                (
                    "server_name",
                    "alias",
                    "description",
                    "instructions",
                    "url",
                    "spec_path",
                    "transport",
                    "auth_type",
                    "credentials",
                    "updated_at",
                    "updated_by",
                    "mcp_info",
                    "mcp_access_groups",
                    "allowed_tools",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "extra_headers",
                    "static_headers",
                    "env_vars",
                    "status",
                    "last_health_check",
                    "health_check_error",
                    "command",
                    "args",
                    "env",
                    "issuer",
                    "authorization_url",
                    "token_url",
                    "registration_url",
                    "oauth2_flow",
                    "oauth_identity_binding",
                    "token_exchange_endpoint",
                    "audience",
                    "subject_token_type",
                    "token_exchange_profile",
                    "allow_all_keys",
                    "available_on_public_internet",
                    "delegate_auth_to_upstream",
                    "oauth_passthrough",
                    "dcr_bridge",
                    "per_server_oauth_discovery",
                    "forward_client_meta",
                    "is_byok",
                    "byok_description",
                    "byok_api_key_help_url",
                    "source_url",
                    "timeout",
                    "max_concurrent_requests",
                    "rpm",
                    "events",
                    "approval_status",
                    "submitted_by",
                    "submitted_at",
                    "reviewed_at",
                    "review_notes",
                ),
                (
                    "credentials",
                    "mcp_info",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "static_headers",
                    "env_vars",
                    "env",
                    "oauth_identity_binding",
                    "events",
                ),
            ),
            rust_database.utc(expected_at),
        )

    async def create_server(self, values: Mapping[str, object]) -> "LiteLLM_MCPServerTable":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.create_server(
            encode_fields(
                values,
                (
                    "server_id",
                    "server_name",
                    "alias",
                    "description",
                    "instructions",
                    "url",
                    "spec_path",
                    "transport",
                    "auth_type",
                    "credentials",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "mcp_info",
                    "mcp_access_groups",
                    "allowed_tools",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "extra_headers",
                    "static_headers",
                    "env_vars",
                    "status",
                    "last_health_check",
                    "health_check_error",
                    "command",
                    "args",
                    "env",
                    "issuer",
                    "authorization_url",
                    "token_url",
                    "registration_url",
                    "oauth2_flow",
                    "oauth_identity_binding",
                    "token_exchange_endpoint",
                    "audience",
                    "subject_token_type",
                    "token_exchange_profile",
                    "allow_all_keys",
                    "available_on_public_internet",
                    "delegate_auth_to_upstream",
                    "oauth_passthrough",
                    "dcr_bridge",
                    "per_server_oauth_discovery",
                    "forward_client_meta",
                    "is_byok",
                    "byok_description",
                    "byok_api_key_help_url",
                    "source_url",
                    "timeout",
                    "max_concurrent_requests",
                    "rpm",
                    "events",
                    "approval_status",
                    "submitted_by",
                    "submitted_at",
                    "reviewed_at",
                    "review_notes",
                ),
                (
                    "credentials",
                    "mcp_info",
                    "tool_name_to_display_name",
                    "tool_name_to_description",
                    "pinned_tools",
                    "static_headers",
                    "env_vars",
                    "env",
                    "oauth_identity_binding",
                    "events",
                ),
            )
        )
        return LiteLLM_MCPServerTable.model_validate_json(stored)

    async def runtime_servers(self, *, use_writer: bool = False) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.runtime_servers(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]

    async def granted_identifiers(self, identifiers: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.granted_identifiers(list(identifiers))
        return rust_database.raw_rows(stored)

    async def saved_server_names(self, leaving_out: str, draft: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.saved_server_names(leaving_out, draft)
        return rust_database.raw_rows(stored)

    async def servers_with_accounts(self, server_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.servers_with_accounts(list(server_ids))
        return rust_database.raw_rows(stored)
