from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel


class RaivanaGuardrailConfigModelOptionalParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    tool_legs: dict[str, str] | None = Field(  # mutable-ok: the UI renders a key/value editor only for a dict type
        default=None,
        description=(
            "Tool name glob to the legs that tool gives the conversation, checked before servers. "
            "Legs are P for private data, U for untrusted input, and E for sending data out, e.g. send_email: E."
        ),
    )
    unknown_tool_legs: str | None = Field(
        default=None,
        description="Legs for a tool that neither servers nor tool_legs matches. Leave empty for none.",
    )
    enforcement: Literal["block", "log"] | None = Field(
        default=None,
        description="block refuses the response, log only records the finding. Leave empty to block.",
    )


class RaivanaGuardrailConfigModel(GuardrailConfigModel[RaivanaGuardrailConfigModelOptionalParams]):
    model_config = ConfigDict(frozen=True)

    servers: dict[str, str] | None = Field(  # mutable-ok: the UI renders a key/value editor only for a dict type
        default=None,
        description=(
            "MCP server prefix in tool names to the Raivana manifest that describes its tools, e.g. "
            "filesystem: filesystem. Raivana's README lists the manifests it ships."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Raivana"
