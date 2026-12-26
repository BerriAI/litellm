from collections.abc import Mapping

from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
from litellm.llms.opencode.common_utils import is_opencode_api_base
from litellm.secret_managers.main import get_secret_str


class OpenCodeGoDecisionsConfig(OpenAIDecisionsConfig):
    """OpenCode Go/Zen models are cataloged as `opencode_go/<model>`; their Decisions API is OpenAI-compatible.

    Credentials are strictly OpenCode's: a caller-supplied or OPENCODE_* env key is the bearer
    token and never falls back to OpenAI's own credentials (the same guard
    `VercelAIGatewayDecisionsConfig` enforces), because `get_llm_provider` resolves the
    opencode base and key before this config runs.
    """

    path = "/inference/openai/v1/decisions"

    def get_default_api_base(self) -> str | None:
        return "https://opencode.ai"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        api_base = (
            api_base
            or get_secret_str("OPENCODE_GO_API_BASE")
            or get_secret_str("OPENCODE_API_BASE")
            or self.get_default_api_base()
        )
        if api_base is None:
            return None
        # get_llm_provider injects the chat endpoint base (go_api_base, e.g.
        # https://opencode.ai/inference/go/openai/v1) for opencode_go models, but the
        # Decisions API lives at the origin of opencode.ai, so normalize any opencode.ai
        # zen/inference base to its origin before the decisions path is joined.
        return "https://opencode.ai" if is_opencode_api_base(api_base) else api_base

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return api_key or get_secret_str("OPENCODE_GO_API_KEY") or get_secret_str("OPENCODE_API_KEY")

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key
