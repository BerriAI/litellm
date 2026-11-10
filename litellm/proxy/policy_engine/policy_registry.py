"""
Policy Registry - In-memory storage for policies.

Handles storing, retrieving, and managing policies.

Policies define WHAT guardrails to apply. WHERE they apply is defined
by policy_attachments (see AttachmentRegistry).
"""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    cast,  # noqa: TID251  # prisma types the condition/pipeline Json columns as str, but reads return decoded values
)

from typing_extensions import ReadOnly

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, iter_items, require_get
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PolicyRepository
from litellm.types.proxy.policy_engine import (
    GuardrailPipeline,
    PipelineStep,
    Policy,
    PolicyCondition,
    PolicyCreateRequest,
    PolicyDBResponse,
    PolicyGuardrails,
    PolicyUpdateRequest,
    PolicyVersionCompareResponse,
    PolicyVersionListResponse,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

# Prefix for policy version IDs in request body. Use policy_<uuid> to execute a specific version.
POLICY_VERSION_ID_PREFIX: Final = "policy_"


def _dict_fields(value: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(value)
    return fields if isinstance(value, dict) else None


def _pipeline_step(step_data: object) -> object:
    step_fields: Final = _dict_fields(step_data)
    return PipelineStep.model_validate(dict(**step_fields)) if step_fields is not None else step_data


class _PolicyRow(Protocol):
    policy_id: str
    policy_name: str
    version_number: int
    version_status: str
    parent_version_id: str | None
    is_latest: bool
    published_at: datetime | None
    production_at: datetime | None
    inherit: str | None
    description: str | None
    guardrails_add: list[str] | None
    guardrails_remove: list[str] | None
    condition: dict[str, object] | None
    pipeline: dict[str, object] | None
    created_at: datetime
    updated_at: datetime
    created_by: str | None
    updated_by: str | None


class _PolicyVersionSourceRow(Protocol):
    @property
    def policy_id(self) -> str: ...

    @property
    def policy_name(self) -> str: ...

    @property
    def version_number(self) -> int: ...

    @property
    def inherit(self) -> str | None: ...

    @property
    def description(self) -> str | None: ...

    @property
    def guardrails_add(self) -> Sequence[str] | None: ...

    @property
    def guardrails_remove(self) -> Sequence[str] | None: ...

    @property
    def condition(self) -> Mapping[str, object] | str | None: ...

    @property
    def pipeline(self) -> Mapping[str, object] | str | None: ...


class _PolicyTableClient(Protocol):
    async def create(self, data: Mapping[str, object]) -> _PolicyRow: ...

    async def find_unique(self, where: Mapping[str, object]) -> _PolicyRow | None: ...

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        order: Mapping[str, str] | None = None,
    ) -> Sequence[_PolicyRow]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> _PolicyRow: ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

    async def delete(self, where: Mapping[str, object]) -> _PolicyRow | None: ...

    async def delete_many(self, where: Mapping[str, object]) -> int: ...


def _policy_table(prisma_client: "PrismaClient") -> _PolicyTableClient:
    table: Final = PolicyRepository(prisma_client).table
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the decoded condition/pipeline
        "_PolicyTableClient", table
    )


def _policy_version_source_table(prisma_client: "PrismaClient") -> "TableActions[_PolicyVersionSourceRow]":
    table: Final[TableActions[_PolicyVersionSourceRow]] = PolicyRepository(prisma_client).table
    return table


def _row_to_policy_db_response(row: _PolicyRow) -> PolicyDBResponse:
    """Build PolicyDBResponse from a Prisma LiteLLM_PolicyTable row."""
    return PolicyDBResponse(
        policy_id=row.policy_id,
        policy_name=row.policy_name,
        version_number=getattr(row, "version_number", 1),
        version_status=getattr(row, "version_status", "production"),
        parent_version_id=getattr(row, "parent_version_id", None),
        is_latest=getattr(row, "is_latest", True),
        published_at=getattr(row, "published_at", None),
        production_at=getattr(row, "production_at", None),
        inherit=row.inherit,
        description=row.description,
        guardrails_add=row.guardrails_add or [],
        guardrails_remove=row.guardrails_remove or [],
        condition=row.condition,
        pipeline=row.pipeline,
        created_at=row.created_at,
        updated_at=row.updated_at,
        created_by=row.created_by,
        updated_by=row.updated_by,
    )


class _AttributeView(TypedDict):
    value: ReadOnly[object]


def _attribute_of(source: object, name: str) -> object:
    attribute: Final[_AttributeView] = {"value": getattr(source, name)}
    return attribute["value"]


_Key: Final = TypeVar("_Key")
_Value: Final = TypeVar("_Value")


def _same_or_new(
    current: dict[_Key, _Value], synced: dict[_Key, _Value]
) -> dict[_Key, _Value]:  # mutable-ok: registry containers are dicts
    """The current container when a sync produced the same entries, so the cached policy engine stays valid"""
    return current if list(current.items()) == list(synced.items()) else synced


class PolicyRegistry:
    """
    In-memory registry for storing and managing policies.

    This is a singleton that holds all loaded policies and provides
    methods to access them.

    Policies define WHAT guardrails to apply:
    - Base guardrails via guardrails.add/remove
    - Inheritance via inherit field
    - Conditional guardrails via condition.model
    """

    def __init__(self):
        self._policies: dict[str, Policy] = {}
        self._config_policies: Mapping[str, Policy] = {}
        self._sources: Mapping[str, Literal["db", "config"]] = {}
        self._policies_by_id: dict[str, tuple[str, Policy]] = {}
        self._initialized: bool = False

    def load_policies(self, policies_config: Mapping[str, dict[str, object]]) -> None:
        """
        Load policies from a configuration dictionary.

        Args:
            policies_config: Dictionary mapping policy names to policy definitions.
                            This is the raw config from the YAML file.
        """
        self._policies = {}
        self._config_policies = {}
        self._sources = {}
        self._policies_by_id = {}

        self._policies = {
            policy_name: self._parse_config_policy(policy_name, policy_data)
            for policy_name, policy_data in policies_config.items()
        }

        self._config_policies = dict(self._policies)
        self._sources = {policy_name: "config" for policy_name in self._policies}
        self._initialized = True
        verbose_proxy_logger.info("Loaded %s policies", len(self._policies))

    def _parse_config_policy(self, policy_name: str, policy_data: Mapping[str, object]) -> Policy:
        try:
            policy: Final = self.parse_policy(policy_name, policy_data)
        except Exception as e:
            verbose_proxy_logger.error("Error loading policy '%s': %s", policy_name, e)
            raise ValueError(f"Invalid policy '{policy_name}': {e}") from e
        verbose_proxy_logger.debug("Loaded policy: %s", policy_name)
        return policy

    def parse_policy(self, policy_name: str, policy_data: Mapping[str, object]) -> Policy:
        """
        Parse a policy from raw configuration data.

        Args:
            policy_name: Name of the policy
            policy_data: Raw policy configuration

        Returns:
            Parsed Policy object
        """
        # Parse guardrails
        guardrails_data: Final = policy_data.get("guardrails", {})
        guardrails_fields: Final = _dict_fields(guardrails_data)
        if guardrails_fields is not None:
            guardrails = PolicyGuardrails.model_validate(
                {
                    "add": guardrails_fields.get("add"),
                    "remove": guardrails_fields.get("remove"),
                }
            )
        else:
            # Handle legacy format where guardrails might be a list
            guardrails = PolicyGuardrails.model_validate({"add": guardrails_data if guardrails_data else None})

        # Parse condition (simple model-based condition)
        condition = None
        condition_data: Final = policy_data.get("condition")
        if condition_data:
            condition = PolicyCondition.model_validate({"model": require_get(condition_data).get("model")})

        # Parse pipeline (optional ordered guardrail execution)
        pipeline: Final = PolicyRegistry._parse_pipeline(policy_data.get("pipeline"))

        return Policy.model_validate(
            {
                "inherit": policy_data.get("inherit"),
                "description": policy_data.get("description"),
                "guardrails": guardrails,
                "condition": condition,
                "pipeline": pipeline,
            }
        )

    _parse_policy = parse_policy

    @staticmethod
    def _parse_pipeline(
        pipeline_data: object,
    ) -> GuardrailPipeline | None:
        """Parse a pipeline configuration from raw data."""
        if pipeline_data is None:
            return None

        pipeline_fields: Final = require_get(pipeline_data)
        steps_data: Final = pipeline_fields.get("steps", [])
        steps: Final = [_pipeline_step(step_data) for step_data in iter_items(steps_data)]

        return GuardrailPipeline.model_validate(
            {
                "mode": pipeline_fields.get("mode", "pre_call"),
                "steps": steps,
            }
        )

    def get_policy(self, policy_name: str) -> Policy | None:
        """
        Get a policy by name.

        Args:
            policy_name: Name of the policy to retrieve

        Returns:
            Policy object if found, None otherwise
        """
        return self._policies.get(policy_name)

    def get_all_policies(self) -> dict[str, Policy]:
        """
        Get all loaded policies.

        Returns:
            Dictionary mapping policy names to Policy objects
        """
        return self._policies.copy()

    def current_policies(self) -> Mapping[str, Policy]:
        """The live policies container. Every change replaces it instead of mutating it, so callers may cache
        anything derived from it for as long as it stays the same object"""
        return self._policies

    def current_versions(self) -> Mapping[str, tuple[str, Policy]]:
        """The live policy-version cache, replaced on every change like ``current_policies``"""
        return self._policies_by_id

    def get_policy_names(self) -> list[str]:
        """
        Get list of all policy names.

        Returns:
            List of policy names
        """
        return list(self._policies.keys())

    def has_policy(self, policy_name: str) -> bool:
        """
        Check if a policy exists.

        Args:
            policy_name: Name of the policy to check

        Returns:
            True if policy exists, False otherwise
        """
        return policy_name in self._policies

    def is_initialized(self) -> bool:
        """
        Check if the registry has been initialized with policies.

        Returns:
            True if policies have been loaded, False otherwise
        """
        return self._initialized

    def clear(self) -> None:
        """
        Clear all policies from the registry.
        """
        self._policies = {}
        self._config_policies = {}
        self._sources = {}
        self._initialized = False

    def get_source(self, policy_name: str) -> Literal["db", "config"] | None:
        """
        Return the provenance of an in-memory policy, or None if unknown.
        """
        return self._sources.get(policy_name)

    def list_config_policies(self) -> Mapping[str, Policy]:
        """
        Return the policies loaded from config.yaml, keyed by policy name.
        """
        return dict(self._config_policies)

    def add_policy(self, policy_name: str, policy: Policy, source: Literal["db", "config"] = "db") -> None:
        """
        Add or update a single policy.

        Args:
            policy_name: Name of the policy
            policy: Policy object to add
            source: Provenance of the policy ("db" or "config")
        """
        self._policies = {**self._policies, policy_name: policy}
        self._sources = {**self._sources, policy_name: source}
        if source == "config":
            self._config_policies = {**self._config_policies, policy_name: policy}
        self._initialized = True
        verbose_proxy_logger.debug("Added/updated policy: %s", policy_name)

    def remove_policy(self, policy_name: str) -> bool:
        """
        Remove a policy by name. If a config-defined policy shares the name,
        it is restored immediately instead of waiting for the next DB sync.

        Args:
            policy_name: Name of the policy to remove

        Returns:
            True if policy was removed, False if it didn't exist
        """
        if policy_name not in self._policies:
            return False
        config_fallback: Final = self._config_policies.get(policy_name)
        if config_fallback is not None:
            self._policies = {**self._policies, policy_name: config_fallback}
            self._sources = {**self._sources, policy_name: "config"}
            verbose_proxy_logger.debug("Removed policy: %s; restored config-defined version", policy_name)
            return True
        self._policies = {name: policy for name, policy in self._policies.items() if name != policy_name}
        self._sources = {name: source for name, source in self._sources.items() if name != policy_name}
        verbose_proxy_logger.debug("Removed policy: %s", policy_name)
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Database CRUD Methods
    # ─────────────────────────────────────────────────────────────────────────

    async def add_policy_to_db(
        self,
        policy_request: PolicyCreateRequest,
        prisma_client: "PrismaClient",
        created_by: str | None = None,
    ) -> PolicyDBResponse:
        """
        Add a policy to the database.

        Args:
            policy_request: The policy creation request
            prisma_client: The Prisma client instance
            created_by: User who created the policy

        Returns:
            PolicyDBResponse with the created policy
        """
        try:
            now: Final = datetime.now(timezone.utc)
            # Build data dict; new policy is v1 production
            data: Final[dict[str, object]] = {
                "policy_name": policy_request.policy_name,
                "version_number": 1,
                "version_status": "production",
                "is_latest": True,
                "production_at": now,
                "guardrails_add": policy_request.guardrails_add or [],
                "guardrails_remove": policy_request.guardrails_remove or [],
                "created_at": now,
                "updated_at": now,
            }

            # Only add optional fields if they have values
            if policy_request.inherit is not None:
                data["inherit"] = policy_request.inherit
            if policy_request.description is not None:
                data["description"] = policy_request.description
            if created_by is not None:
                data["created_by"] = created_by
                data["updated_by"] = created_by
            if policy_request.condition is not None:
                data["condition"] = json.dumps(policy_request.condition.model_dump())
            if policy_request.pipeline is not None:
                validated_pipeline: Final = GuardrailPipeline.model_validate(policy_request.pipeline)
                data["pipeline"] = json.dumps(validated_pipeline.model_dump())

            created_policy: Final = await _policy_table(prisma_client).create(data=data)

            # Also add to in-memory registry
            policy: Final = self.parse_policy(
                policy_request.policy_name,
                {
                    "inherit": policy_request.inherit,
                    "description": policy_request.description,
                    "guardrails": {
                        "add": policy_request.guardrails_add,
                        "remove": policy_request.guardrails_remove,
                    },
                    "condition": (policy_request.condition.model_dump() if policy_request.condition else None),
                    "pipeline": policy_request.pipeline,
                },
            )
            self.add_policy(policy_request.policy_name, policy)

            return _row_to_policy_db_response(created_policy)
        except Exception as e:
            verbose_proxy_logger.exception("Error adding policy to DB: %s", e)
            raise Exception(f"Error adding policy to DB: {e}")

    async def update_policy_in_db(
        self,
        policy_id: str,
        policy_request: PolicyUpdateRequest,
        prisma_client: "PrismaClient",
        updated_by: str | None = None,
    ) -> PolicyDBResponse:
        """
        Update a policy in the database. Only draft versions can be updated.

        Args:
            policy_id: The ID of the policy to update
            policy_request: The policy update request
            prisma_client: The Prisma client instance
            updated_by: User who updated the policy

        Returns:
            PolicyDBResponse with the updated policy

        Raises:
            Exception: If policy is not in draft status (only drafts are editable).
        """
        try:
            existing: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id})
            if existing is None:
                raise Exception(f"Policy with ID {policy_id} not found")
            version_status: Final = getattr(existing, "version_status", "production")
            if version_status != "draft":
                raise Exception(f"Only draft versions can be updated. This policy has status '{version_status}'.")

            # Build update data - only include fields that are set
            update_data: Final[dict[str, object]] = {
                "updated_at": datetime.now(timezone.utc),
                "updated_by": updated_by,
            }

            if policy_request.policy_name is not None:
                update_data["policy_name"] = policy_request.policy_name
            if policy_request.inherit is not None:
                update_data["inherit"] = policy_request.inherit
            if policy_request.description is not None:
                update_data["description"] = policy_request.description
            if policy_request.guardrails_add is not None:
                update_data["guardrails_add"] = policy_request.guardrails_add
            if policy_request.guardrails_remove is not None:
                update_data["guardrails_remove"] = policy_request.guardrails_remove
            if policy_request.condition is not None:
                update_data["condition"] = json.dumps(policy_request.condition.model_dump())
            if policy_request.pipeline is not None:
                validated_pipeline: Final = GuardrailPipeline.model_validate(policy_request.pipeline)
                update_data["pipeline"] = json.dumps(validated_pipeline.model_dump())

            updated_policy: Final = await _policy_table(prisma_client).update(
                where={"policy_id": policy_id},
                data=update_data,
            )

            # Do NOT update in-memory registry: drafts are not loaded into memory.

            return _row_to_policy_db_response(updated_policy)
        except Exception as e:
            verbose_proxy_logger.exception("Error updating policy in DB: %s", e)
            raise Exception(f"Error updating policy in DB: {e}")

    async def delete_policy_from_db(
        self,
        policy_id: str,
        prisma_client: "PrismaClient",
    ) -> Mapping[str, str]:
        """
        Delete a policy version from the database.

        If the deleted version was production, it is removed from the in-memory
        registry. No other version is auto-promoted; admin must explicitly promote.

        Args:
            policy_id: The ID of the policy version to delete
            prisma_client: The Prisma client instance

        Returns:
            Dict with "message" and optional "warning" if production was deleted.
        """
        try:
            policy: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id})

            if policy is None:
                raise Exception(f"Policy with ID {policy_id} not found")

            version_status: Final = getattr(policy, "version_status", "production")
            policy_name: Final = policy.policy_name

            # Delete from DB
            await _policy_table(prisma_client).delete(where={"policy_id": policy_id})

            result: Final[dict[str, str]] = {"message": f"Policy {policy_id} deleted successfully"}

            # Remove from in-memory registry only if this was the production version
            if version_status == "production":
                self.remove_policy(policy_name)
                if self.get_source(policy_name) == "config":
                    result["warning"] = (
                        "Production version was deleted. The config-defined policy with the same name is active again."
                    )
                else:
                    result["warning"] = (
                        "Production version was deleted. No other version was promoted. "
                        "Promote another version to production if this policy should remain active."
                    )

            return result
        except Exception as e:
            verbose_proxy_logger.exception("Error deleting policy from DB: %s", e)
            raise Exception(f"Error deleting policy from DB: {e}")

    async def get_policy_by_id_from_db(
        self,
        policy_id: str,
        prisma_client: "PrismaClient",
    ) -> PolicyDBResponse | None:
        """
        Get a policy by ID from the database.

        Args:
            policy_id: The ID of the policy to retrieve
            prisma_client: The Prisma client instance

        Returns:
            PolicyDBResponse if found, None otherwise
        """
        try:
            policy: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id})

            if policy is None:
                return None

            return _row_to_policy_db_response(policy)
        except Exception as e:
            verbose_proxy_logger.exception("Error getting policy from DB: %s", e)
            raise Exception(f"Error getting policy from DB: {e}")

    def _parse_version_row(self, row: _PolicyRow) -> Policy:
        return self.parse_policy(
            row.policy_name,
            {
                "inherit": row.inherit,
                "description": row.description,
                "guardrails": {
                    "add": row.guardrails_add or [],
                    "remove": row.guardrails_remove or [],
                },
                "condition": row.condition,
                "pipeline": row.pipeline,
            },
        )

    def get_policy_by_id_for_request(self, policy_id: str) -> tuple[str, Policy] | None:
        """
        Return a policy version by ID from in-memory cache (no DB access).

        Used when the request body specifies policy_<uuid> to execute a specific version
        (e.g. published or draft). The cache is populated by sync_policies_from_db,
        which loads draft and published versions keyed by policy_id.

        Args:
            policy_id: The policy version ID (raw UUID, no prefix)

        Returns:
            (policy_name, Policy) if found, None otherwise
        """
        return self._policies_by_id.get(policy_id)

    async def get_all_policies_from_db(
        self,
        prisma_client: "PrismaClient",
        version_status: str | None = None,
    ) -> list[PolicyDBResponse]:
        """
        Get all policies from the database, optionally filtered by version_status.

        Args:
            prisma_client: The Prisma client instance
            version_status: If set, only return policies with this status
                           ("draft", "published", "production").

        Returns:
            List of PolicyDBResponse objects
        """
        try:
            where: Final[dict[str, str]] = {}
            if version_status is not None:
                where["version_status"] = version_status

            policies: Final = await _policy_table(prisma_client).find_many(
                where=where if where else None,
                order={"created_at": "desc"},
            )

            return [_row_to_policy_db_response(p) for p in policies]
        except Exception as e:
            verbose_proxy_logger.exception("Error getting policies from DB: %s", e)
            raise Exception(f"Error getting policies from DB: {e}")

    async def sync_policies_from_db(
        self,
        prisma_client: "PrismaClient",
    ) -> None:
        """
        Sync policies from the database to in-memory registry.
        - Production versions are loaded into _policies (by policy name) for resolution.
        - Config-loaded policies are preserved; on a name conflict the DB version wins.
        - Draft and published versions are loaded into _policies_by_id so request-body
          policy_<uuid> overrides can be resolved without DB access in the hot path.
        """
        try:
            production: Final = await self.get_all_policies_from_db(prisma_client, version_status="production")
            db_policies: Final = {
                policy_response.policy_name: self.parse_policy(
                    policy_response.policy_name,
                    {
                        "inherit": policy_response.inherit,
                        "description": policy_response.description,
                        "guardrails": {
                            "add": policy_response.guardrails_add,
                            "remove": policy_response.guardrails_remove,
                        },
                        "condition": policy_response.condition,
                        "pipeline": policy_response.pipeline,
                    },
                )
                for policy_response in production
            }
            for policy_name in set(db_policies) & set(self._config_policies):
                verbose_proxy_logger.warning(
                    "Policy '%s' is defined in both config.yaml and the DB; the DB version takes precedence",
                    policy_name,
                )
            config_sources: Mapping[str, Literal["db", "config"]] = {name: "config" for name in self._config_policies}
            db_sources: Final[Mapping[str, Literal["db", "config"]]] = {name: "db" for name in db_policies}
            self._policies = _same_or_new(self._policies, {**self._config_policies, **db_policies})
            self._sources = {**config_sources, **db_sources}

            non_production: Final = await _policy_table(prisma_client).find_many(
                where={"version_status": {"in": ["draft", "published"]}},
                order={"created_at": "desc"},
            )
            self._policies_by_id = _same_or_new(
                self._policies_by_id,
                {row.policy_id: (row.policy_name, self._parse_version_row(row)) for row in non_production},
            )

            self._initialized = True
            verbose_proxy_logger.info(
                "Synced %s production policies and %s draft/published (by ID) from DB to in-memory registry (%s config-defined policies preserved)",
                len(production),
                len(non_production),
                len(self._config_policies),
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error syncing policies from DB: %s", e)
            raise Exception(f"Error syncing policies from DB: {e}")

    async def resolve_guardrails_from_db(
        self,
        policy_name: str,
        prisma_client: "PrismaClient",
    ) -> list[str]:
        """
        Resolve all guardrails for a policy from the database.

        Resolves the inheritance chain with the policy engine over the production versions.

        Args:
            policy_name: Name of the policy to resolve
            prisma_client: The Prisma client instance

        Returns:
            List of resolved guardrail names
        """
        from litellm.rust_bridge.policy_engine import build_policy_engine

        try:
            # Load only production versions so inheritance resolves against production
            policies: Final = await self.get_all_policies_from_db(prisma_client, version_status="production")

            temp_policies: Final[dict[str, Policy]] = {
                policy_response.policy_name: self.parse_policy(
                    policy_response.policy_name,
                    {
                        "inherit": policy_response.inherit,
                        "description": policy_response.description,
                        "guardrails": {
                            "add": policy_response.guardrails_add,
                            "remove": policy_response.guardrails_remove,
                        },
                        "condition": policy_response.condition,
                        "pipeline": policy_response.pipeline,
                    },
                )
                for policy_response in policies
            }

            resolved_policy: Final = build_policy_engine(temp_policies).policy_guardrails(policy_name)

            return sorted(resolved_policy.guardrails)
        except Exception as e:
            verbose_proxy_logger.exception("Error resolving guardrails from DB: %s", e)
            raise Exception(f"Error resolving guardrails from DB: {e}")

    async def get_versions_by_policy_name(
        self,
        policy_name: str,
        prisma_client: "PrismaClient",
    ) -> PolicyVersionListResponse:
        """
        Get all versions of a policy by name, ordered by version_number descending.

        Args:
            policy_name: Name of the policy
            prisma_client: The Prisma client instance

        Returns:
            PolicyVersionListResponse with policy_name and list of versions
        """
        try:
            rows: Final = await _policy_table(prisma_client).find_many(
                where={"policy_name": policy_name},
                order={"version_number": "desc"},
            )
            versions: Final = [_row_to_policy_db_response(r) for r in rows]
            return PolicyVersionListResponse(
                policy_name=policy_name,
                versions=versions,
                total_count=len(versions),
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error getting versions: %s", e)
            raise Exception(f"Error getting versions: {e}")

    async def create_new_version(
        self,
        policy_name: str,
        prisma_client: "PrismaClient",
        source_policy_id: str | None = None,
        created_by: str | None = None,
    ) -> PolicyDBResponse:
        """
        Create a new draft version of a policy. Copies all fields from the source.
        Source is current production if source_policy_id is None.

        Args:
            policy_name: Name of the policy
            prisma_client: The Prisma client instance
            source_policy_id: Policy ID to clone from; if None, use current production
            created_by: User who created the version

        Returns:
            PolicyDBResponse for the new draft version
        """
        try:
            if source_policy_id is not None:
                source = await _policy_version_source_table(prisma_client).find_unique(
                    where={"policy_id": source_policy_id}
                )
                if source is None:
                    raise Exception(f"Source policy {source_policy_id} not found")
                if source.policy_name != policy_name:
                    raise Exception(f"Source policy name '{source.policy_name}' does not match '{policy_name}'")
            else:
                # Find current production version for this policy_name
                prod: Final = await _policy_version_source_table(prisma_client).find_first(
                    where={
                        "policy_name": policy_name,
                        "version_status": "production",
                    }
                )
                if prod is None:
                    raise Exception(f"No production version found for policy '{policy_name}'")
                source = prod

            # Next version number
            latest: Final = await _policy_version_source_table(prisma_client).find_first(
                where={"policy_name": policy_name},
                order={"version_number": "desc"},
            )
            next_num: Final = (latest.version_number + 1) if latest else 1

            now: Final = datetime.now(timezone.utc)
            # Set is_latest=False on all existing versions for this policy_name
            await _policy_table(prisma_client).update_many(
                where={"policy_name": policy_name},
                data={"is_latest": False},
            )

            data: Final[dict[str, object]] = {
                "policy_name": policy_name,
                "version_number": next_num,
                "version_status": "draft",
                "parent_version_id": source.policy_id,
                "is_latest": True,
                "published_at": None,
                "production_at": None,
                "inherit": source.inherit,
                "description": source.description,
                "guardrails_add": source.guardrails_add or [],
                "guardrails_remove": source.guardrails_remove or [],
                "created_at": now,
                "updated_at": now,
                "created_by": created_by,
                "updated_by": created_by,
            }
            # Prisma expects Json fields as JSON strings on create (same as add_policy_to_db)
            if source.condition is not None:
                data["condition"] = (
                    json.dumps(source.condition) if isinstance(source.condition, dict) else source.condition
                )
            if source.pipeline is not None:
                data["pipeline"] = json.dumps(source.pipeline) if isinstance(source.pipeline, dict) else source.pipeline

            created: Final = await _policy_table(prisma_client).create(data=data)
            return _row_to_policy_db_response(created)
        except Exception as e:
            verbose_proxy_logger.exception("Error creating new version: %s", e)
            raise Exception(f"Error creating new version: {e}")

    async def update_version_status(
        self,
        policy_id: str,
        new_status: str,
        prisma_client: "PrismaClient",
        updated_by: str | None = None,
    ) -> PolicyDBResponse:
        """
        Update a policy version's status. Valid transitions:
        - draft -> published (sets published_at)
        - published -> production (sets production_at, demotes current production to published, updates in-memory)
        - production -> published (demotes, removes from in-memory)
        - draft -> production: NOT allowed (must publish first)
        - published -> draft: NOT allowed

        Args:
            policy_id: The policy version ID
            new_status: "published" or "production"
            prisma_client: The Prisma client instance
            updated_by: User who updated

        Returns:
            PolicyDBResponse for the updated version
        """
        try:
            if new_status not in ("published", "production"):
                raise Exception(f"Invalid status '{new_status}'. Use 'published' or 'production'.")

            row: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id})
            if row is None:
                raise Exception(f"Policy with ID {policy_id} not found")

            current: Final = getattr(row, "version_status", "production")
            policy_name: Final = row.policy_name
            now: Final = datetime.now(timezone.utc)

            if new_status == "published":
                if current != "draft":
                    raise Exception(f"Only draft versions can be published. Current status: '{current}'.")
                updated = await _policy_table(prisma_client).update(
                    where={"policy_id": policy_id},
                    data={
                        "version_status": "published",
                        "published_at": now,
                        "updated_at": now,
                        "updated_by": updated_by,
                    },
                )
                return _row_to_policy_db_response(updated)

            # new_status == "production"
            if current not in ("draft", "published"):
                raise Exception(
                    f"Only draft or published versions can be promoted to production. Current: '{current}'."
                )
            # Plan: "draft -> production" NOT allowed
            if current == "draft":
                raise Exception("Cannot promote draft directly to production. Publish the version first.")

            # Demote current production to published
            await _policy_table(prisma_client).update_many(
                where={
                    "policy_name": policy_name,
                    "version_status": "production",
                },
                data={
                    "version_status": "published",
                    "updated_at": now,
                    "updated_by": updated_by,
                },
            )

            # Promote this version to production
            updated = await _policy_table(prisma_client).update(
                where={"policy_id": policy_id},
                data={
                    "version_status": "production",
                    "production_at": now,
                    "updated_at": now,
                    "updated_by": updated_by,
                },
            )

            # Update in-memory registry: remove old production (by name), add this one
            self.remove_policy(policy_name)
            policy: Final = self.parse_policy(
                policy_name,
                {
                    "inherit": updated.inherit,
                    "description": updated.description,
                    "guardrails": {
                        "add": updated.guardrails_add or [],
                        "remove": updated.guardrails_remove or [],
                    },
                    "condition": updated.condition,
                    "pipeline": updated.pipeline,
                },
            )
            self.add_policy(policy_name, policy)

            return _row_to_policy_db_response(updated)
        except Exception as e:
            verbose_proxy_logger.exception("Error updating version status: %s", e)
            raise Exception(f"Error updating version status: {e}")

    async def compare_versions(
        self,
        policy_id_a: str,
        policy_id_b: str,
        prisma_client: "PrismaClient",
    ) -> PolicyVersionCompareResponse:
        """
        Compare two policy versions and return field-by-field diffs.

        Args:
            policy_id_a: First policy version ID
            policy_id_b: Second policy version ID
            prisma_client: The Prisma client instance

        Returns:
            PolicyVersionCompareResponse with both versions and field_diffs
        """
        try:
            a: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id_a})
            b: Final = await _policy_table(prisma_client).find_unique(where={"policy_id": policy_id_b})
            if a is None:
                raise Exception(f"Policy {policy_id_a} not found")
            if b is None:
                raise Exception(f"Policy {policy_id_b} not found")

            resp_a: Final = _row_to_policy_db_response(a)
            resp_b: Final = _row_to_policy_db_response(b)

            # Compare fields that are part of policy content (not metadata)
            compare_fields: Final = (
                "inherit",
                "description",
                "guardrails_add",
                "guardrails_remove",
                "condition",
                "pipeline",
            )
            field_diffs: Final[dict[str, dict[str, object]]] = {}
            for field in compare_fields:
                val_a = _attribute_of(resp_a, field)
                val_b = _attribute_of(resp_b, field)
                if val_a != val_b:
                    field_diffs[field] = {"version_a": val_a, "version_b": val_b}

            return PolicyVersionCompareResponse(
                version_a=resp_a,
                version_b=resp_b,
                field_diffs=field_diffs,
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error comparing versions: %s", e)
            raise Exception(f"Error comparing versions: {e}")

    async def delete_all_versions(
        self,
        policy_name: str,
        prisma_client: "PrismaClient",
    ) -> Mapping[str, str]:
        """
        Delete all versions of a policy. Also removes from in-memory registry.

        Args:
            policy_name: Name of the policy
            prisma_client: The Prisma client instance

        Returns:
            Dict with "message" and optional "warning" if a config-defined policy took over.
        """
        try:
            await _policy_table(prisma_client).delete_many(where={"policy_name": policy_name})
            self.remove_policy(policy_name)
            message: Final = f"All versions of policy '{policy_name}' deleted successfully"
            if self.get_source(policy_name) == "config":
                return {
                    "message": message,
                    "warning": (
                        "All DB versions were deleted. The config-defined policy with the same name is active again."
                    ),
                }
            return {"message": message}
        except Exception as e:
            verbose_proxy_logger.exception("Error deleting all versions: %s", e)
            raise Exception(f"Error deleting all versions: {e}")


# Global singleton instance
_policy_registry: PolicyRegistry | None = None


def get_policy_registry() -> PolicyRegistry:
    """
    Get the global PolicyRegistry singleton.

    Returns:
        The global PolicyRegistry instance
    """
    global _policy_registry
    if _policy_registry is None:
        _policy_registry = PolicyRegistry()
    return _policy_registry
