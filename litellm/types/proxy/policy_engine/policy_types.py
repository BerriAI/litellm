"""
Core policy type definitions.

Policy Engine Configuration:
```yaml
policies:
  global-baseline:
    description: "Base guardrails for all requests"
    guardrails:
      add: [pii_blocker]

  healthcare-compliance:
    inherit: global-baseline
    guardrails:
      add: [hipaa_audit]
    condition:
      model: "gpt-4"  # exact match or regex pattern

policy_attachments:
  - policy: global-baseline
    scope: "*"
  - policy: healthcare-compliance
    teams: [healthcare-team]
```

Key concepts:
- `policies`: Define WHAT guardrails to apply (with inheritance via `inherit` and `guardrails.add`/`remove`)
- `policy_attachments`: Define WHERE policies apply (teams, keys, models)
- `condition`: Optional model condition for when guardrails apply
"""

from typing import Final

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline

DEFAULT_ATTACHMENT_DESCRIPTION: Final = (
    "Apply this attachment only when no matching non-default attachment runs on the same hook. "
    "A policy whose guardrails are all steps of its pipeline and run only on the pipeline's mode "
    "runs only on that mode. Any other policy counts as running on every hook, so defaults on every hook are "
    "skipped when it matches."
)

# ─────────────────────────────────────────────────────────────────────────────
# Policy Condition
# ─────────────────────────────────────────────────────────────────────────────


class PolicyCondition(LiteLLMBaseModel):
    """
    Condition for when a policy's guardrails apply.

    Currently supports model-based conditions with exact match or regex.

    Example YAML:
    ```yaml
    condition:
      model: "gpt-4"           # exact match
      model: "gpt-4.*"         # regex pattern
      model: ["gpt-4", "gpt-4-turbo"]  # list of exact matches
    ```
    """

    model: str | list[str] | None = Field(
        default=None,
        description="Model name(s) to match. Can be exact string, regex pattern, or list.",
    )

    model_config = ConfigDict(extra="forbid")


# ─────────────────────────────────────────────────────────────────────────────
# Policy Scope (used internally by attachments)
# ─────────────────────────────────────────────────────────────────────────────


class PolicyScope(LiteLLMBaseModel):
    """
    Defines the scope for matching requests.

    Used internally by PolicyAttachment to define WHERE a policy applies.

    Scope Fields:
    | Field  | What it matches | Wildcard support      | Default behavior    |
    |--------|-----------------|----------------------|---------------------|
    | teams  | Team aliases    | *, healthcare-*      | None → matches all  |
    | keys   | Key aliases     | *, dev-key-*         | None → matches all  |
    | models | Model names     | *, bedrock/*, gpt-*  | None → matches all  |
    | tags   | Key/team tags   | *, health-*, prod-*  | None → not checked  |

    If teams/keys/models is None or empty, it defaults to matching everything (["*"]).
    If tags is None or empty, the tag dimension is NOT checked (matches all).
    A request must match ALL specified scope fields for the attachment to apply.
    """

    teams: list[str] | None = Field(
        default=None,
        description="Team aliases or wildcard patterns. Use '*' for all teams.",
    )
    keys: list[str] | None = Field(
        default=None,
        description="Key aliases or wildcard patterns. Use '*' for all keys.",
    )
    models: list[str] | None = Field(
        default=None,
        description="Model names or wildcard patterns. Use '*' for all models.",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Tag patterns to match against key/team tags. Supports wildcards (e.g., health-*).",
    )

    model_config = ConfigDict(extra="forbid")

    def get_teams(self) -> list[str]:
        """Returns teams list, defaulting to ['*'] if not specified."""
        return self.teams if self.teams else ["*"]

    def get_keys(self) -> list[str]:
        """Returns keys list, defaulting to ['*'] if not specified."""
        return self.keys if self.keys else ["*"]

    def get_models(self) -> list[str]:
        """Returns models list, defaulting to ['*'] if not specified."""
        return self.models if self.models else ["*"]

    def get_tags(self) -> list[str]:
        """Returns tags list, defaulting to empty list if not specified.

        Unlike teams/keys/models, empty tags means 'do not check tags'
        rather than 'match all'. This is because tags are opt-in scoping.
        """
        return self.tags if self.tags else []


# ─────────────────────────────────────────────────────────────────────────────
# Policy Guardrails
# ─────────────────────────────────────────────────────────────────────────────


class PolicyGuardrails(LiteLLMBaseModel):
    """
    Defines guardrails to add or remove in a policy.

    - `add`: List of guardrail names to add (on top of inherited guardrails)
    - `remove`: List of guardrail names to remove (from inherited guardrails)

    This supports the inheritance pattern where child policies can:
    - Add new guardrails on top of parent's guardrails
    - Remove specific guardrails inherited from parent
    """

    add: list[str] | None = Field(
        default=None,
        description="Guardrail names to add to this policy.",
    )
    remove: list[str] | None = Field(
        default=None,
        description="Guardrail names to remove (typically from inherited policy).",
    )

    model_config = ConfigDict(extra="forbid")

    def get_add(self) -> list[str]:
        """Returns add list, defaulting to empty list if not specified."""
        return self.add if self.add else []

    def get_remove(self) -> list[str]:
        """Returns remove list, defaulting to empty list if not specified."""
        return self.remove if self.remove else []


# ─────────────────────────────────────────────────────────────────────────────
# Policy
# ─────────────────────────────────────────────────────────────────────────────


class Policy(LiteLLMBaseModel):
    """
    A policy that defines WHAT guardrails to apply.

    Policies define guardrails but NOT where they apply - that's done via policy_attachments.

    Policies can inherit from other policies using the `inherit` field.
    When inheriting:
    - Guardrails from `guardrails.add` are added to the inherited guardrails
    - Guardrails from `guardrails.remove` are removed from the inherited guardrails

    Policies can have a `condition` for model-based guardrail application.

    Example configuration:
    ```yaml
    policies:
      global-baseline:
        description: "Base guardrails for all requests"
        guardrails:
          add:
            - pii_blocker
            - phi_blocker

      healthcare-compliance:
        inherit: global-baseline
        description: "HIPAA compliance for healthcare"
        guardrails:
          add:
            - hipaa_audit

      gpt4-safety:
        description: "Extra safety for GPT-4 models"
        guardrails:
          add:
            - toxicity_filter
        condition:
          model: "gpt-4.*"  # regex pattern

    policy_attachments:
      - policy: global-baseline
        scope: "*"
      - policy: healthcare-compliance
        teams: [healthcare-team]
      - policy: gpt4-safety
        scope: "*"
    ```
    """

    inherit: str | None = Field(
        default=None,
        description="Name of the parent policy to inherit from.",
    )
    description: str | None = Field(
        default=None,
        description="Human-readable description of the policy.",
    )
    guardrails: PolicyGuardrails = Field(
        default_factory=PolicyGuardrails,
        description="Guardrails configuration with add/remove lists.",
    )
    condition: PolicyCondition | None = Field(
        default=None,
        description="Optional condition for when this policy's guardrails apply.",
    )
    pipeline: GuardrailPipeline | None = Field(
        default=None,
        description="Optional pipeline for ordered, conditional guardrail execution.",
    )

    model_config = ConfigDict(extra="forbid")


# ─────────────────────────────────────────────────────────────────────────────
# Policy Attachments
# ─────────────────────────────────────────────────────────────────────────────


class PolicyAttachment(LiteLLMBaseModel):
    """
    Attaches a policy to a scope - defines WHERE a policy applies.

    Attachments are REQUIRED to make policies active. A policy without
    an attachment will not be applied to any requests.

    Example YAML:
    ```yaml
    policy_attachments:
      - policy: global-baseline
        scope: "*"  # applies to all requests
      - policy: healthcare-compliance
        teams: [healthcare-team, medical-research]
      - policy: dev-safety
        keys: ["dev-key-*", "test-key-*"]
      - policy: gpt4-specific
        models: ["gpt-4", "gpt-4-turbo"]
    ```
    """

    policy: str = Field(
        description="Name of the policy to attach.",
    )
    scope: str | None = Field(
        default=None,
        description="Use '*' for global scope (applies to all requests).",
    )
    teams: list[str] | None = Field(
        default=None,
        description="Team aliases or patterns this attachment applies to.",
    )
    keys: list[str] | None = Field(
        default=None,
        description="Key aliases or patterns this attachment applies to.",
    )
    models: list[str] | None = Field(
        default=None,
        description="Model names or patterns this attachment applies to.",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Tag patterns this attachment applies to. Supports wildcards (e.g., health-*).",
    )
    priority: int | None = Field(
        default=None,
        ge=-2147483648,
        le=2147483647,
        description="Explicit execution order, lower runs first. Prioritised attachments run before those without one.",
    )
    default: bool = Field(
        default=False,
        description=DEFAULT_ATTACHMENT_DESCRIPTION,
    )

    model_config = ConfigDict(extra="forbid")

    def is_global(self) -> bool:
        """Check if this is a global attachment (scope='*')."""
        return self.scope == "*"

    def to_policy_scope(self) -> PolicyScope:
        """Convert attachment to a PolicyScope for matching."""
        if self.is_global():
            return PolicyScope(teams=["*"], keys=["*"], models=["*"])
        return PolicyScope(
            teams=self.teams,
            keys=self.keys,
            models=self.models,
            tags=self.tags,
        )


class PolicyConfig(LiteLLMBaseModel):
    """
    Root configuration for all policies.

    Maps policy names to their Policy definitions.
    """

    policies: dict[str, Policy] = Field(
        default_factory=dict,
        description="Map of policy names to Policy objects.",
    )

    model_config = ConfigDict(extra="forbid")
