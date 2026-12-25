import re
from collections.abc import Collection, Mapping
from typing import Final
from urllib.parse import urlsplit

import httpx

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams

CLAUDE_PLATFORM_SERVICE_NAME: Final = "aws-external-anthropic"
_CLAUDE_PLATFORM_HOST: Final = re.compile(r"aws-external-anthropic\.([a-z0-9-]+)\.api\.aws")

CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY: Final = "claude_platform_unsupported_params"
CLAUDE_PLATFORM_ON_AWS_WORKSPACE_PARAMS: Final = frozenset(
    {"workspace_id", "aws_workspace_id", "anthropic_workspace_id", "anthropic-workspace-id"}
)
CLAUDE_PLATFORM_ON_AWS_NON_REQUEST_PARAMS: Final = CLAUDE_PLATFORM_ON_AWS_WORKSPACE_PARAMS | {
    CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY
}
CLAUDE_PLATFORM_ON_AWS_UNSUPPORTED_REQUEST_PARAMS: Final = frozenset({"context_management"})


def filter_claude_platform_request_body(
    params: Mapping[str, object],
    unsupported_override: frozenset[str] | None = None,
    log_dropped: bool = True,
) -> dict[str, object]:
    unsupported: Final = (
        unsupported_override if unsupported_override is not None else CLAUDE_PLATFORM_ON_AWS_UNSUPPORTED_REQUEST_PARAMS
    )
    dropped_unsupported: Final = tuple(k for k in params if k in unsupported)
    if dropped_unsupported and log_dropped:
        verbose_logger.warning(
            "bedrock/claude_platform: dropping unsupported Messages API param(s) %s from the request body; "
            "the Claude Platform on AWS endpoint rejects unknown fields. The request will proceed without them.",
            dropped_unsupported,
        )
    return {
        k: v
        for k, v in params.items()
        if k not in CLAUDE_PLATFORM_ON_AWS_NON_REQUEST_PARAMS and k not in unsupported and not k.startswith("aws_")
    }


def resolve_unsupported_override(
    litellm_params: Mapping[str, object] | GenericLiteLLMParams,
    optional_params: Mapping[str, object] | None = None,
    log_invalid: bool = True,
) -> frozenset[str] | None:
    from_optional: Final = (optional_params or {}).get(CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY)
    raw: Final = (
        from_optional
        if from_optional is not None
        else litellm_params.get(CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY)
    )
    if raw is None:
        return None
    if isinstance(raw, (list, set, frozenset, tuple)):
        return frozenset(str(item) for item in raw)
    if log_invalid:
        verbose_logger.warning(
            "bedrock/claude_platform: ignoring claude_platform_unsupported_params of type %s; "
            "expected a list of param names. Using the default unsupported-param set.",
            type(raw).__name__,
        )
    return None


def ignored_extra_body_settings(
    extra_body: Mapping[str, object],
    workspace_id: object,
    aws_params: Collection[str],
    optional_params: Mapping[str, object],
    litellm_params: Mapping[str, object],
) -> tuple[str, ...]:
    def ignored(key: str, value: object) -> bool:
        if key in CLAUDE_PLATFORM_ON_AWS_WORKSPACE_PARAMS:
            return str(value) != workspace_id
        applied: Final = optional_params.get(key)
        return key in aws_params and value != (applied if applied is not None else litellm_params.get(key))

    return tuple(key for key, value in extra_body.items() if value is not None and ignored(key, value))


class BedrockClaudePlatformMixin(BaseAWSLLM):
    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: base passes response headers as a dict
    ) -> BedrockError:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    @staticmethod
    def _get_workspace_id(optional_params: Mapping[str, object], litellm_params: Mapping[str, object]) -> str | None:
        workspace_id = (
            optional_params.get("workspace_id")
            or litellm_params.get("workspace_id")
            or optional_params.get("aws_workspace_id")
            or litellm_params.get("aws_workspace_id")
            or optional_params.get("anthropic-workspace-id")
            or litellm_params.get("anthropic-workspace-id")
        )
        if workspace_id is None:
            workspace_id = optional_params.get("anthropic_workspace_id") or litellm_params.get("anthropic_workspace_id")
        if workspace_id is not None:
            return str(workspace_id)
        return get_secret_str("ANTHROPIC_AWS_WORKSPACE_ID") or get_secret_str("ANTHROPIC_WORKSPACE_ID")

    @staticmethod
    def required_workspace_id(
        optional_params: Mapping[str, object], litellm_params: Mapping[str, object], model: str
    ) -> str:
        workspace_id: Final = BedrockClaudePlatformMixin._get_workspace_id(optional_params, litellm_params)
        if workspace_id is None:
            raise litellm.AuthenticationError(
                message=(
                    "Missing Claude Platform on AWS workspace_id - pass workspace_id or aws_workspace_id or "
                    "anthropic-workspace-id or anthropic_workspace_id or set ANTHROPIC_AWS_WORKSPACE_ID or "
                    "ANTHROPIC_WORKSPACE_ID"
                ),
                llm_provider="bedrock",
                model=model,
            )
        return workspace_id

    def _get_required_aws_region_name(self, optional_params: Mapping[str, object]) -> str:
        aws_region_name: Final = (
            optional_params.get("aws_region_name")
            or get_secret_str("AWS_REGION_NAME")
            or get_secret_str("AWS_REGION")
            or get_secret_str("AWS_DEFAULT_REGION")
        )
        if aws_region_name is None:
            raise litellm.AuthenticationError(
                message=(
                    "Missing AWS region for Claude Platform on AWS. Pass "
                    "`aws_region_name` or set a standard AWS region environment value."
                ),
                llm_provider="bedrock",
                model="",
            )
        self._validate_aws_region_name(str(aws_region_name))
        return str(aws_region_name)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        api_base = (
            api_base
            or litellm.api_base
            or get_secret_str("ANTHROPIC_AWS_BASE_URL")
            or get_secret_str("ANTHROPIC_AWS_API_BASE")
        )
        if api_base is None:
            aws_region_name: Final = self._get_required_aws_region_name(optional_params)
            api_base = f"https://{CLAUDE_PLATFORM_SERVICE_NAME}.{aws_region_name}.api.aws"
        return ensure_api_route(api_base, "v1/messages")

    def sign_request(
        self,
        headers: dict[str, object],
        optional_params: dict[str, object],
        request_data: dict[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict[str, object], bytes | None]:
        if api_key or get_secret_str("ANTHROPIC_AWS_API_KEY"):
            return headers, None

        host_region: Final = _CLAUDE_PLATFORM_HOST.fullmatch(urlsplit(api_base).hostname or "")
        return self._sign_request(
            service_name=CLAUDE_PLATFORM_SERVICE_NAME,
            headers=headers,
            optional_params=(
                optional_params if host_region is None else {**optional_params, "aws_region_name": host_region.group(1)}
            ),
            request_data=request_data,
            api_base=api_base,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )
