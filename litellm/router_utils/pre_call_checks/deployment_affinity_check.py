"""
Unified deployment affinity (session stickiness) for the Router.

Features (independently enable-able):
1. Responses API continuity: when a `previous_response_id` is provided, route to the
   deployment that generated the original response (highest priority).
2. API-key affinity: map an API key hash -> deployment id for a TTL and re-use that
   deployment for subsequent requests to the same router deployment model name
   (alias-safe, aligns to `model_map_information.model_map_key`).

This is designed to support "implicit prompt caching" scenarios (no explicit cache_control),
where routing to a consistent deployment is still beneficial.
"""

import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final, TypeVar, cast

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.affinity_cache import (
    ROUTER_SESSION_PINS_TARGET,
    claim_affinity_pin,
    set_local_affinity_pin,
)
from litellm.constants import (
    SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.integrations.custom_logger import CustomLogger, Span
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import deployment_ids_failed_in_request
from litellm.redis.stores.router_session_pins import (
    DeploymentPin,
    DeploymentSessionPin,
    PinKey,
    RouterSessionPinStore,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CallTypes

_DeploymentT = TypeVar("_DeploymentT", bound=Mapping[str, object])


class DeploymentAffinityCacheValue(TypedDict, closed=True):
    model_id: ReadOnly[str]


def _affinity_response_fields(response: object) -> Mapping[str, object]:
    return (
        TypeAdapter(Mapping[str, object]).validate_python(response)
        if isinstance(response, Mapping)
        else {name: getattr(response, name, None) for name in ("response", "status", "error")}
    )


def completed_affinity_response(response: object) -> bool:
    if response is None:
        return False
    envelope: Final = _affinity_response_fields(response)
    if envelope.get("error") is not None or envelope.get("status") not in (None, "completed"):
        return False
    nested: Final = envelope.get("response")
    fields: Final = _affinity_response_fields(nested) if nested is not None else envelope
    return (
        fields.get("response") is None and fields.get("error") is None and fields.get("status") in (None, "completed")
    )


VALID_MODEL_GROUP_AFFINITY_FLAGS: Final = frozenset(
    {
        "deployment_affinity",
        "responses_api_deployment_check",
        "session_affinity",
        "encrypted_content_affinity",
    }
)


def warn_on_unknown_model_group_affinity_flags(model_group_affinity_config: Mapping[str, Sequence[str]] | None) -> None:
    """`model_group_affinity_config` is one Router-level config consumed by two callbacks:
    DeploymentAffinityCheck acts on three of the flags and EncryptedContentAffinityCheck
    on the fourth, so typo detection lives here at the schema, not inside either consumer.
    """
    if model_group_affinity_config is None:
        return
    for group, flags in model_group_affinity_config.items():
        unknown = set(flags) - VALID_MODEL_GROUP_AFFINITY_FLAGS
        if unknown:
            verbose_router_logger.warning(
                "model_group_affinity_config: unknown flag(s) %s for model group '%s'; will be ignored. Valid flags: %s",
                unknown,
                group,
                VALID_MODEL_GROUP_AFFINITY_FLAGS,
            )


class DeploymentAffinityCheck(CustomLogger):
    """
    Router deployment affinity callback.

    NOTE: This is a Router-only callback intended to be wired through
    `Router(optional_pre_call_checks=[...])`.
    """

    USER_ID_AFFINITY_PREFIX: Final = "user_id:"

    def __init__(
        self,
        pins: RouterSessionPinStore,
        ttl_seconds: int,
        enable_user_key_affinity: bool,
        enable_responses_api_affinity: bool,
        enable_session_id_affinity: bool = False,
        model_group_affinity_config: dict[str, list[str]] | None = None,
        is_priority_group: Callable[[str], bool] | None = None,
        session_affinity_repin_on_failover: bool = False,
        session_pin_admits: Callable[
            [str, Mapping[str, object], Sequence[AllMessageValues] | None, Mapping[str, object]], Awaitable[bool]
        ]
        | None = None,
        registered_deployment_ids: Callable[[str, str | None], Sequence[str]] | None = None,
        deployments_named: Callable[[str], Sequence[Mapping[str, object]]] | None = None,
        is_routing_group: Callable[[str], bool] | None = None,
    ):
        super().__init__()
        self.session_pin_admits = session_pin_admits
        self.registered_deployment_ids = registered_deployment_ids
        self.deployments_named = deployments_named
        self.is_routing_group = is_routing_group
        self.pins: Final = pins
        self.ttl_seconds = ttl_seconds
        self.enable_user_key_affinity = enable_user_key_affinity
        self.enable_responses_api_affinity = enable_responses_api_affinity
        self.enable_session_id_affinity = enable_session_id_affinity
        self.model_group_affinity_config: dict[str, list[str]] = model_group_affinity_config or {}
        self.is_priority_group = is_priority_group
        self.session_affinity_repin_on_failover = session_affinity_repin_on_failover

    def _get_effective_flags(self, model_group: str) -> tuple[bool, bool, bool]:
        """
        Return (enable_user_key_affinity, enable_responses_api_affinity, enable_session_id_affinity)
        for the given model group.

        If the model group has an explicit entry in model_group_affinity_config, use it.
        Otherwise fall back to the global instance flags.
        """
        group_checks: Final = self.model_group_affinity_config.get(model_group)
        if group_checks is not None:
            return (
                "deployment_affinity" in group_checks,
                "responses_api_deployment_check" in group_checks,
                "session_affinity" in group_checks,
            )
        return (
            self.enable_user_key_affinity,
            self.enable_responses_api_affinity,
            self.enable_session_id_affinity,
        )

    @staticmethod
    def _looks_like_sha256_hex(value: str) -> bool:
        if len(value) != 64:
            return False
        try:
            int(value, 16)
        except ValueError:
            return False
        return True

    @staticmethod
    def _hash_user_key(user_key: str) -> str:
        """
        Hash user identifiers before storing them in cache keys.

        This avoids putting raw API keys / user identifiers into Redis keys (and therefore
        into logs/metrics), while keeping the cache key stable and a fixed length.
        """
        # If the proxy already provides a stable SHA-256 (e.g. `metadata.user_api_key_hash`),
        # keep it as-is to avoid double-hashing and to make correlation/debugging possible.
        if DeploymentAffinityCheck._looks_like_sha256_hex(user_key):
            return user_key.lower()

        return hashlib.sha256(user_key.encode("utf-8")).hexdigest()

    @staticmethod
    def _get_model_map_key_from_litellm_model_name(
        litellm_model_name: str,
    ) -> str | None:
        """
        Best-effort derivation of a stable "model map key" for affinity scoping.

        The intent is to align with `standard_logging_payload.model_map_information.model_map_key`,
        which is typically the base model identifier (stable across deployments/endpoints).

        Notes:
        - When the model name is in "provider/model" format, the provider prefix is stripped.
        - For Azure, the string after "azure/" is commonly an *Azure deployment name*, which may
          differ across instances. If `base_model` is not explicitly set, we skip deriving a
          model-map key from the model string to avoid generating unstable keys.
        """
        if not litellm_model_name:
            return None

        if "/" not in litellm_model_name:
            return litellm_model_name

        provider_prefix, remainder = litellm_model_name.split("/", 1)
        if provider_prefix == "azure":
            return None

        return remainder

    @staticmethod
    def _get_model_map_key_from_deployment(deployment: Mapping[str, object]) -> str | None:
        """
        Derive a stable model-map key from a router deployment dict.

        Primary source: `deployment.model_name` (Router's canonical group name after
        alias resolution). This is stable across provider-specific deployments (e.g.,
        Azure/Vertex/Bedrock for the same logical model) and aligns with
        `model_map_information.model_map_key` in standard logging.

        Prefer `base_model` when available (important for Azure), otherwise fall back to
        parsing `litellm_params.model`.
        """
        model_info: Final = deployment.get("model_info")
        team_model: Final = DeploymentAffinityCheck._team_model(model_info)
        if team_model is not None:
            return DeploymentAffinityCheck._team_pin_group(*team_model)

        model_name: Final = deployment.get("model_name")
        if isinstance(model_name, str) and model_name:
            return model_name

        if isinstance(model_info, dict):
            base_model = model_info.get("base_model")
            if isinstance(base_model, str) and base_model:
                return base_model

        litellm_params: Final = deployment.get("litellm_params")
        if isinstance(litellm_params, dict):
            base_model = litellm_params.get("base_model")
            if isinstance(base_model, str) and base_model:
                return base_model
            litellm_model_name: Final = litellm_params.get("model")
            if isinstance(litellm_model_name, str) and litellm_model_name:
                return DeploymentAffinityCheck._get_model_map_key_from_litellm_model_name(litellm_model_name)

        return None

    @staticmethod
    def _team_model(model_info: object) -> tuple[str, str] | None:
        """``(team_id, public name)`` of a team-scoped deployment, whose own ``model_name`` is unique to it."""
        info: Final = as_str_mapping(model_info) or {}
        team_id: Final = info.get("team_id")
        public_name: Final = info.get("team_public_model_name")
        if not isinstance(team_id, str) or not isinstance(public_name, str):
            return None
        return (team_id, public_name) if team_id and public_name else None

    @staticmethod
    def _team_pin_group(team_id: str, public_name: str) -> str:
        return f"team:{len(team_id)}:{team_id}:{public_name}"

    def _request_group(self, request_kwargs: Mapping[str, object], model_group: str | None) -> str | None:
        """The routing group a call uses when its deployments have separate internal model names."""
        if self.is_routing_group is None:
            return model_group
        requested: Final = self._first_metadata_value(self._iter_metadata_dicts(request_kwargs), "model_group")
        for candidate in (requested, model_group):
            if candidate and self.is_routing_group(candidate):
                return candidate
        return model_group

    def _pin_group(self, request_kwargs: Mapping[str, object], model_group: str) -> str:
        """The name ``model_group``'s pins are stored under, which is per team for a team-scoped deployment."""
        team_model: Final = self._team_model(self._served_model_info(request_kwargs))
        if team_model is not None:
            return self._team_pin_group(*team_model)
        return self._request_group(request_kwargs, model_group) or model_group

    @classmethod
    def _served_model_info(cls, request_kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
        return next(
            (
                model_info
                for candidate in (
                    request_kwargs.get("model_info"),
                    *(metadata.get("model_info") for metadata in cls._iter_metadata_dicts(request_kwargs)),
                )
                if (model_info := as_str_mapping(candidate)) is not None
            ),
            None,
        )

    @classmethod
    def _served_group(cls, request_kwargs: Mapping[str, object]) -> tuple[str | None, str | None]:
        """``(model group, team id)`` of the request's deployment: a team-scoped deployment belongs to
        its team's public name, any other to its ``deployment_model_name``."""
        team_model: Final = cls._team_model(cls._served_model_info(request_kwargs))
        if team_model is not None:
            return team_model[1], team_model[0]
        return cls.get_served_deployment_name(request_kwargs), None

    def _served_flags(self, request_kwargs: Mapping[str, object], model_group: str) -> tuple[bool, bool, bool]:
        """The flags of the served deployment's group. A ``model_group_affinity_config`` entry for its own
        ``model_name`` wins over its team's public name, since a group mixing shared and team-scoped
        deployments is configured, and read, under that one name."""
        deployment_name: Final = self.get_served_deployment_name(request_kwargs)
        request_group: Final = self._request_group(request_kwargs, model_group) or model_group
        return self._get_effective_flags(
            deployment_name
            if deployment_name is not None and deployment_name in self.model_group_affinity_config
            else request_group
        )

    @classmethod
    def get_served_deployment_name(cls, request_kwargs: Mapping[str, object]) -> str | None:
        """The ``model_name`` of the deployment that served the request."""
        return next(
            (
                value
                for metadata in cls._iter_metadata_dicts(request_kwargs)
                if isinstance(value := metadata.get("deployment_model_name"), str) and value
            ),
            None,
        )

    def _routing_group_fallback_keys(self, request_kwargs: Mapping[str, object], model: str) -> tuple[str, ...]:
        request_group: Final = self._request_group(request_kwargs, model) or model
        return (request_group,) if request_group else ()

    @staticmethod
    def _get_stable_model_map_keys_from_deployments(
        healthy_deployments: Sequence[Mapping[str, object]],
    ) -> tuple[str, ...]:
        """
        Only use model-map key scoping when it is stable across the deployment set.

        This prevents accidentally keying on per-deployment identifiers like Azure deployment
        names (when `base_model` is not configured). A set mixing shared and team-scoped
        deployments has one key for each kind, since a pin is stored under its own deployment's key.
        """
        keys: Final = tuple(
            (
                DeploymentAffinityCheck._team_model(deployment.get("model_info")) is not None,
                DeploymentAffinityCheck._get_model_map_key_from_deployment(deployment),
            )
            for deployment in healthy_deployments
        )
        shared_keys: Final = frozenset(key for is_team, key in keys if not is_team)
        team_keys: Final = frozenset(key for is_team, key in keys if is_team)
        if None in shared_keys | team_keys or len(shared_keys) > 1 or len(team_keys) > 1:
            return ()
        return tuple(key for key in (*shared_keys, *team_keys) if key is not None)

    @staticmethod
    def _shorten_for_logs(value: str, keep: int = 8) -> str:
        if len(value) <= keep:
            return value
        return f"{value[:keep]}..."

    @classmethod
    def get_affinity_cache_key(cls, model_group: str, user_key: str) -> DeploymentPin:
        return DeploymentPin(model_group=model_group, caller=user_key)

    @classmethod
    def get_session_affinity_cache_key(
        cls, model_group: str, session_id: str, user_key: str | None
    ) -> DeploymentSessionPin:
        """Session pins are scoped by the caller so two callers reusing the same client-supplied session_id cannot
        read or steer each other's pin."""
        return DeploymentSessionPin(model_group=model_group, caller=user_key, session_id=session_id)

    @staticmethod
    def _get_session_id_from_metadata_dict(metadata: Mapping[object, object]) -> str | None:
        session_id: Final = metadata.get("session_id")
        if session_id is None or metadata.get(SESSION_ID_GENERATED_METADATA_KEY):
            return None
        return str(session_id)

    @staticmethod
    def _iter_metadata_dicts(request_kwargs: Mapping[str, object]) -> tuple[Mapping[object, object], ...]:
        """
        Return all metadata dicts available on the request.

        Depending on the endpoint, Router may populate `metadata` or `litellm_metadata`.
        Users may also send one or both, so we check both (rather than using `or`).
        """
        return tuple(
            cast(Mapping[object, object], metadata)  # cast-ok: isinstance proves mapping shape; values remain opaque
            for key in ("litellm_metadata", "metadata")
            if isinstance(metadata := request_kwargs.get(key), dict)
        )

    @staticmethod
    def _first_metadata_value(metadata_dicts: Sequence[Mapping[object, object]], key: str) -> str | None:
        value: Final = next((metadata[key] for metadata in metadata_dicts if metadata.get(key) is not None), None)
        return None if value is None else str(value)

    @classmethod
    def get_user_key_from_request_kwargs(cls, request_kwargs: Mapping[str, object]) -> str | None:
        """
        Extract a stable affinity key from request kwargs.

        Source (proxy): `metadata.user_api_key_hash`, a virtual key's hash or a session key. For a
        caller that carries neither, `metadata.user_api_key_user_id` stands in for it,
        namespaced under `USER_ID_AFFINITY_PREFIX` so a user id can never alias a key hash.

        Note: the OpenAI `user` parameter is an end-user identifier and is intentionally
        not used for deployment affinity.
        """
        metadata_dicts: Final = cls._iter_metadata_dicts(request_kwargs)
        user_api_key_hash: Final = cls._first_metadata_value(metadata_dicts, "user_api_key_hash")
        if user_api_key_hash is not None:
            return user_api_key_hash
        user_id: Final = cls._first_metadata_value(metadata_dicts, "user_api_key_user_id")
        if user_id is None:
            return None
        return f"{cls.USER_ID_AFFINITY_PREFIX}{user_id}"

    @staticmethod
    def _get_session_id_from_request_kwargs(request_kwargs: Mapping[str, object]) -> str | None:
        metadata_dicts: Final = DeploymentAffinityCheck._iter_metadata_dicts(request_kwargs)
        conversation_id: Final = next(
            (
                value
                for metadata in metadata_dicts
                if isinstance(value := metadata.get(SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY), str)
                and value
            ),
            None,
        )
        if conversation_id is not None:
            return conversation_id
        for metadata in metadata_dicts:
            session_id = DeploymentAffinityCheck._get_session_id_from_metadata_dict(metadata=metadata)
            if session_id is not None:
                return session_id
        return None

    @staticmethod
    def _get_marker_session_affinity_ttl(request_kwargs: Mapping[str, object]) -> int | None:
        """TTL from the session-affinity marker the Router stamps at pre-routing time
        when an auto-router routed this request with session_affinity enabled.
        Marker presence enables session pinning for this request only; anything that
        is not a positive int is treated as absent."""
        for metadata in DeploymentAffinityCheck._iter_metadata_dicts(request_kwargs):
            ttl = metadata.get(SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY)
            if isinstance(ttl, int) and not isinstance(ttl, bool) and ttl > 0:
                return ttl
        return None

    @staticmethod
    def _pinned_model_id(stored: object) -> str | None:
        """Deployment id held by a stored pin, for both the dict shape this writes and the
        bare string older writers left behind. None when the value is neither."""
        if isinstance(stored, dict):
            model_id: Final = stored.get("model_id")
            return str(model_id) if model_id is not None else None
        if isinstance(stored, str):
            return stored
        return None

    def _set_local_pin(self, cache_key: PinKey, value: object, ttl_seconds: int) -> None:
        set_local_affinity_pin(self.pins, cache_key, value, ttl_seconds)

    async def _claim_pin(
        self, cache_key: PinKey, pin_value: DeploymentAffinityCacheValue, ttl_seconds: int
    ) -> str | None:
        winner: Final = await claim_affinity_pin(self.pins, cache_key, pin_value, ttl_seconds)
        return self._pinned_model_id(winner)

    async def _claim_caller_pin(
        self,
        model_group: str,
        team_id: str | None,
        cache_key: PinKey,
        pin_value: DeploymentAffinityCacheValue,
        ttl_seconds: int,
    ) -> str | None:
        """A pin whose deployment left the group is taken over; one that is only cooling down is kept."""
        claimed: Final = await self._claim_pin(cache_key, pin_value, ttl_seconds)
        if claimed == pin_value["model_id"] or self.registered_deployment_ids is None:
            return claimed
        registered: Final = self.registered_deployment_ids(model_group, team_id)
        if claimed in registered or pin_value["model_id"] not in registered:
            return claimed
        winner: Final = await claim_affinity_pin(
            self.pins,
            cache_key,
            pin_value,
            ttl_seconds,
            eligible_values=tuple(DeploymentAffinityCacheValue(model_id=model_id) for model_id in registered),
            preserve_legacy_model_ids=True,
        )
        return self._pinned_model_id(winner)

    async def _holds_caller_pin_under_another_name(
        self, request_kwargs: Mapping[str, object], pin_group: str, user_key: str
    ) -> bool:
        """Whether the caller is already pinned, under the other name of a group mixing shared and
        team-scoped deployments, to a deployment still in that group. A second pin for the deployment a
        failover reached would otherwise outrank the first one after its deployment recovers. Only the
        deployments the requested route reaches count, so a request through a team's public name, which
        reads that team's pin alone, still saves it."""
        deployment_name: Final = self.get_served_deployment_name(request_kwargs)
        metadata_dicts: Final = self._iter_metadata_dicts(request_kwargs)
        # An auto-router keeps its own name as ``model_group`` and records the route it picked.
        requested: Final = self._first_metadata_value(
            metadata_dicts, "pre_routing_selected_model"
        ) or self._first_metadata_value(metadata_dicts, "model_group")
        if self.deployments_named is None or self.registered_deployment_ids is None:
            return False
        if deployment_name is None or requested is None:
            return False
        team_id: Final = self.get_served_team_id(request_kwargs) or self._first_metadata_value(
            metadata_dicts, "user_api_key_team_id"
        )
        route_ids: Final = frozenset(self.registered_deployment_ids(requested, team_id))
        named: Final = tuple(
            (deployment, as_str_mapping(deployment.get("model_info")) or {})
            for deployment in self.deployments_named(deployment_name)
        )
        on_route: Final = tuple(deployment for deployment, info in named if info.get("id") in route_ids)
        # A name that reaches the group indirectly, like an auto-router's, lists none of its deployments.
        reachable: Final = on_route or tuple(
            deployment
            for deployment, info in named
            if (team_model := self._team_model(info)) is None or team_model[0] == team_id
        )
        for other_group in self._get_stable_model_map_keys_from_deployments(reachable):
            if other_group == pin_group:
                continue
            model_id = self._pinned_model_id(
                await self.pins.get(self.get_affinity_cache_key(model_group=other_group, user_key=user_key))
            )
            if model_id and self._find_deployment_by_model_id(reachable, model_id) is not None:
                return True
        return False

    @staticmethod
    def _find_deployment_by_model_id(healthy_deployments: Sequence[_DeploymentT], model_id: str) -> _DeploymentT | None:
        for deployment in healthy_deployments:
            model_info = deployment.get("model_info")
            if not isinstance(model_info, dict):
                continue
            deployment_model_id = model_info.get("id")
            if deployment_model_id is not None and str(deployment_model_id) == str(model_id):
                return deployment
        return None

    @with_service_target(ROUTER_SESSION_PINS_TARGET)
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict[str, object] | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict[str, object]]:
        """
        Optionally filter healthy deployments based on:
        1. `previous_response_id` (Responses API continuity) [highest priority]
        2. cached API-key deployment affinity
        """
        request_kwargs = request_kwargs or {}
        typed_healthy_deployments: Final = cast(list[dict[str, object]], healthy_deployments)
        if request_kwargs.get("_target_order") is not None:
            return typed_healthy_deployments

        (
            enable_user_key,
            enable_responses_api,
            enable_session_id,
        ) = self._get_effective_flags(model)

        # 1) Responses API continuity (high priority)
        if enable_responses_api:
            previous_response_id: Final = request_kwargs.get("previous_response_id")
            if previous_response_id is not None:
                responses_model_id = ResponsesAPIRequestUtils.get_model_id_from_response_id(str(previous_response_id))
                if responses_model_id is not None:
                    deployment = self._find_deployment_by_model_id(
                        healthy_deployments=typed_healthy_deployments,
                        model_id=responses_model_id,
                    )
                    if deployment is not None:
                        verbose_router_logger.debug(
                            "DeploymentAffinityCheck: previous_response_id pinning -> deployment=%s",
                            responses_model_id,
                        )
                        return [deployment]

        if self.is_priority_group is not None and self.is_priority_group(model):
            return typed_healthy_deployments

        stable_model_map_keys: Final = self._get_stable_model_map_keys_from_deployments(
            healthy_deployments=typed_healthy_deployments
        ) or self._routing_group_fallback_keys(request_kwargs, model)
        if not stable_model_map_keys:
            return typed_healthy_deployments

        session_affinity_active: Final = (
            enable_session_id or self._get_marker_session_affinity_ttl(request_kwargs=request_kwargs) is not None
        )
        failed_deployment_ids: Final = deployment_ids_failed_in_request(
            cast(Mapping[str, object], request_kwargs)  # cast-ok: request kwargs keys are param names
        )
        user_key: Final = (
            self.get_user_key_from_request_kwargs(request_kwargs=request_kwargs)
            if (session_affinity_active or enable_user_key)
            else None
        )

        # 2) Session-id -> deployment affinity
        session_deployment, declined_session_ids = await self._first_session_pin(
            model,
            stable_model_map_keys if session_affinity_active else (),
            typed_healthy_deployments,
            messages,
            request_kwargs,
            user_key,
            failed_deployment_ids,
            parent_otel_span,
        )
        if session_deployment is not None:
            return [session_deployment]

        # 3) User key -> deployment affinity
        if not enable_user_key or user_key is None:
            return typed_healthy_deployments

        caller_deployment: Final = await self._caller_pin(
            stable_model_map_keys,
            typed_healthy_deployments,
            user_key,
            failed_deployment_ids | declined_session_ids,
        )
        return typed_healthy_deployments if caller_deployment is None else [caller_deployment]

    async def _first_session_pin(
        self,
        model: str,
        stable_model_map_keys: Sequence[str],
        healthy_deployments: Sequence[_DeploymentT],
        messages: Sequence[AllMessageValues] | None,
        request_kwargs: Mapping[str, object],
        user_key: str | None,
        failed_deployment_ids: frozenset[str],
        parent_otel_span: Span | None,
    ) -> tuple[_DeploymentT | None, frozenset[str]]:
        """The session's pinned deployment under the first key that holds one, with the ids of the pins
        ``session_pin_admits`` declined on the way."""
        if not stable_model_map_keys:
            return None, frozenset()
        deployment, declined_id = await self._session_pin(
            model,
            stable_model_map_keys[0],
            healthy_deployments,
            messages,
            request_kwargs,
            user_key,
            failed_deployment_ids,
            parent_otel_span,
        )
        if deployment is not None:
            return deployment, frozenset()
        later_deployment, later_declined_ids = await self._first_session_pin(
            model,
            stable_model_map_keys[1:],
            healthy_deployments,
            messages,
            request_kwargs,
            user_key,
            failed_deployment_ids,
            parent_otel_span,
        )
        declined_ids: Final[frozenset[str]] = frozenset(() if declined_id is None else (declined_id,))
        return later_deployment, later_declined_ids | declined_ids

    async def _caller_pin(
        self,
        stable_model_map_keys: Sequence[str],
        healthy_deployments: Sequence[_DeploymentT],
        user_key: str,
        skipped_deployment_ids: frozenset[str],
    ) -> _DeploymentT | None:
        """The healthy deployment the caller is pinned to, under the first key that holds a usable pin."""
        for stable_model_map_key in stable_model_map_keys:
            model_id = self._pinned_model_id(
                await self.pins.get(self.get_affinity_cache_key(model_group=stable_model_map_key, user_key=user_key))
            )
            if not model_id or model_id in skipped_deployment_ids:
                continue
            deployment = self._find_deployment_by_model_id(healthy_deployments=healthy_deployments, model_id=model_id)
            if deployment is None:
                verbose_router_logger.debug(
                    "DeploymentAffinityCheck: pinned deployment=%s not found in healthy_deployments",
                    model_id,
                )
                continue
            verbose_router_logger.debug(
                "DeploymentAffinityCheck: caller affinity hit -> deployment=%s user_key=%s",
                model_id,
                self._shorten_for_logs(self._hash_user_key(user_key)),
            )
            return deployment
        return None

    async def _session_pin(
        self,
        model: str,
        stable_model_map_key: str,
        healthy_deployments: Sequence[_DeploymentT],
        messages: Sequence[AllMessageValues] | None,
        request_kwargs: Mapping[str, object],
        user_key: str | None,
        failed_deployment_ids: frozenset[str],
        parent_otel_span: Span | None,
    ) -> tuple[_DeploymentT | None, str | None]:
        """The session's pinned deployment, or the id of a pin ``session_pin_admits`` declined, which the
        caller-key pin then skips too so a declined session falls through to the healthy deployments."""
        session_id: Final = self._get_session_id_from_request_kwargs(request_kwargs=request_kwargs)
        if session_id is None:
            return None, None
        session_cache_key: Final = self.get_session_affinity_cache_key(
            model_group=stable_model_map_key, session_id=session_id, user_key=user_key
        )
        session_cache_result: Final = (
            await self._read_shared_session_pin(
                session_cache_key,
                self._get_marker_session_affinity_ttl(request_kwargs) or self.ttl_seconds,
                parent_otel_span,
            )
            if self.session_affinity_repin_on_failover
            else await self.pins.get(session_cache_key)
        )
        session_model_id: Final = self._pinned_model_id(session_cache_result)
        if not session_model_id or session_model_id in failed_deployment_ids:
            return None, None
        session_deployment: Final = self._find_deployment_by_model_id(
            healthy_deployments=healthy_deployments,
            model_id=session_model_id,
        )
        if session_deployment is None:
            verbose_router_logger.debug(
                "DeploymentAffinityCheck: session-id pinned deployment=%s not found in healthy_deployments",
                session_model_id,
            )
            return None, None
        if not await self._session_pin_holds(model, session_deployment, messages, request_kwargs):
            verbose_router_logger.debug(
                "DeploymentAffinityCheck: session-id pinned deployment=%s declined for this request session_id=%s",
                session_model_id,
                session_id,
            )
            return None, session_model_id
        verbose_router_logger.debug(
            "DeploymentAffinityCheck: session-id affinity hit -> deployment=%s session_id=%s",
            session_model_id,
            session_id,
        )
        return session_deployment, None

    async def _session_pin_holds(
        self,
        model: str,
        deployment: Mapping[str, object],
        messages: Sequence[AllMessageValues] | None,
        request_kwargs: Mapping[str, object],
    ) -> bool:
        if self.session_pin_admits is None:
            return True
        try:
            return await self.session_pin_admits(model, deployment, messages, request_kwargs)
        except Exception as error:  # noqa: BLE001  # a pin check that cannot decide keeps the pin, as before it existed
            verbose_router_logger.debug("DeploymentAffinityCheck: session pin check failed: %s", error)
            return True

    async def _read_shared_session_pin(
        self, cache_key: PinKey, ttl_seconds: int, parent_otel_span: Span | None
    ) -> object:
        if not self.pins.has_redis:
            return await self.pins.get(cache_key)
        local_before: Final = self.pins.get_local(cache_key)
        try:
            shared: Final = await self.pins.get_shared(cache_key)
        except Exception:  # noqa: BLE001  # Optional affinity falls back locally on Redis admission or read failure
            verbose_router_logger.debug("Session pin read failed, using pod-local affinity")
            return self.pins.get_local(cache_key)
        if self.pins.get_local(cache_key) == local_before:
            if shared is None:
                self.pins.delete_local(cache_key)
            else:
                self._set_local_pin(cache_key, shared, ttl_seconds)
        return shared

    def get_served_team_id(self, request_kwargs: Mapping[str, object]) -> str | None:
        """The team owning the deployment that served the request, which a caller outside that team can also reach."""
        return self._served_group(request_kwargs)[1]

    def get_repin_model_group(self, request_kwargs: Mapping[str, object]) -> str | None:
        served_group, _ = self._served_group(request_kwargs)
        model_group: Final = self._request_group(request_kwargs, served_group) if served_group is not None else None
        if model_group is None or self._get_session_id_from_request_kwargs(request_kwargs) is None:
            return None
        if (
            not self._served_flags(request_kwargs, model_group)[2]
            and self._get_marker_session_affinity_ttl(request_kwargs) is None
        ):
            return None
        return model_group

    async def async_repin_session_after_success(
        self,
        request_kwargs: Mapping[str, object],
        model_group: str,
        eligible_deployment_ids: frozenset[str],
        group_deployments: Sequence[Mapping[str, object]] = (),
    ) -> None:
        """``group_deployments`` are the deployments sharing the served one's ``model_name``. When they mix
        shared and team-scoped deployments the pin moves under both of their names, since a pin left under
        the other name would send the session back once its old deployment recovers."""
        marker_ttl: Final = self._get_marker_session_affinity_ttl(request_kwargs)
        if not self._served_flags(request_kwargs, model_group)[2] and marker_ttl is None:
            return
        session_id: Final = self._get_session_id_from_request_kwargs(request_kwargs)
        if session_id is None:
            return
        model_info: Final = TypeAdapter(Mapping[str, object]).validate_python(request_kwargs.get("model_info") or {})
        model_id: Final = model_info.get("id")
        if model_id is None or str(model_id) not in eligible_deployment_ids:
            return
        group_keys: Final = self._get_stable_model_map_keys_from_deployments(group_deployments)
        user_key: Final = self.get_user_key_from_request_kwargs(request_kwargs)
        for pin_group in dict.fromkeys(
            (self._pin_group(request_kwargs, model_group), *(group_keys if len(group_keys) > 1 else ()))
        ):
            await claim_affinity_pin(
                self.pins,
                self.get_session_affinity_cache_key(pin_group, session_id, user_key),
                DeploymentAffinityCacheValue(model_id=str(model_id)),
                marker_ttl if marker_ttl is not None else self.ttl_seconds,
                eligible_values=tuple(
                    DeploymentAffinityCacheValue(model_id=value) for value in eligible_deployment_ids
                ),
                preserve_legacy_model_ids=True,
            )

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        """
        Persist/update the API-key -> deployment mapping for this request.

        Why pre-call?
        - LiteLLM runs async success callbacks via a background logging worker for performance.
        - We want affinity to be immediately available for subsequent requests.
        """
        deployment_model_name, team_id = self._served_group(kwargs)

        if not deployment_model_name:
            verbose_router_logger.debug(
                "DeploymentAffinityCheck: deployment_model_name missing in metadata; skipping affinity cache update."
            )
            return None

        # Resolve effective flags for this model group
        (
            enable_user_key,
            _enable_responses_api,
            enable_session_id,
        ) = self._served_flags(kwargs, deployment_model_name)

        marker_session_ttl: Final = self._get_marker_session_affinity_ttl(request_kwargs=kwargs)
        session_affinity_active: Final = enable_session_id or marker_session_ttl is not None

        if not enable_user_key and not session_affinity_active:
            return None

        user_key: Final = (
            self.get_user_key_from_request_kwargs(request_kwargs=kwargs)
            if (enable_user_key or session_affinity_active)
            else None
        )
        session_id: Final = (
            self._get_session_id_from_request_kwargs(request_kwargs=kwargs) if session_affinity_active else None
        )

        if not ((enable_user_key and user_key is not None) or session_id is not None):
            return None

        model_info: Final = self._served_model_info(kwargs)
        if model_info is None:
            # Router sets `model_info` after selecting a deployment. If it's missing, this is
            # likely a non-router call or a call path that doesn't support affinity.
            return None

        model_id: Final = model_info.get("id")
        if not model_id:
            verbose_router_logger.warning("DeploymentAffinityCheck: model_id missing; skipping affinity cache update.")
            return None

        pin_value: Final = DeploymentAffinityCacheValue(model_id=str(model_id))
        pin_group: Final = self._pin_group(kwargs, deployment_model_name)

        if enable_user_key and user_key is not None:
            try:
                cache_key: Final = self.get_affinity_cache_key(model_group=pin_group, user_key=user_key)
                claimed_user_pin: Final = (
                    None
                    if await self._holds_caller_pin_under_another_name(kwargs, pin_group, user_key)
                    else await self._claim_caller_pin(
                        model_group=deployment_model_name,
                        team_id=team_id,
                        cache_key=cache_key,
                        pin_value=pin_value,
                        ttl_seconds=self.ttl_seconds,
                    )
                )
                if claimed_user_pin == pin_value["model_id"]:
                    verbose_router_logger.debug(
                        "DeploymentAffinityCheck: set affinity mapping model_map_key=%s deployment=%s ttl=%s user_key=%s",
                        deployment_model_name,
                        model_id,
                        self.ttl_seconds,
                        self._shorten_for_logs(self._hash_user_key(user_key)),
                    )
                else:
                    verbose_router_logger.debug(
                        "DeploymentAffinityCheck: affinity pin already claimed model_map_key=%s existing=%s ours=%s",
                        deployment_model_name,
                        claimed_user_pin,
                        model_id,
                    )
            except Exception as e:
                # Non-blocking: affinity is a best-effort optimization.
                verbose_router_logger.debug(
                    "DeploymentAffinityCheck: failed to set user key affinity cache. model_map_key=%s error=%s",
                    deployment_model_name,
                    e,
                )

        # Also persist Session-ID affinity if enabled and session-id is provided
        if session_id is not None:
            try:
                session_affinity_ttl: Final = marker_session_ttl if marker_session_ttl is not None else self.ttl_seconds
                session_cache_key: Final = self.get_session_affinity_cache_key(
                    model_group=pin_group, session_id=session_id, user_key=user_key
                )
                claimed_session_pin: Final = await self._claim_pin(
                    cache_key=session_cache_key,
                    pin_value=pin_value,
                    ttl_seconds=session_affinity_ttl,
                )
                if claimed_session_pin == pin_value["model_id"]:
                    verbose_router_logger.debug(
                        "DeploymentAffinityCheck: set session affinity mapping model_map_key=%s deployment=%s ttl=%s session_id=%s",
                        deployment_model_name,
                        model_id,
                        session_affinity_ttl,
                        session_id,
                    )
                else:
                    verbose_router_logger.debug(
                        "DeploymentAffinityCheck: session pin already claimed model_map_key=%s existing=%s ours=%s session_id=%s",
                        deployment_model_name,
                        claimed_session_pin,
                        model_id,
                        session_id,
                    )
            except Exception as e:
                verbose_router_logger.debug(
                    "DeploymentAffinityCheck: failed to set session affinity cache. model_map_key=%s error=%s",
                    deployment_model_name,
                    e,
                )

        return None
