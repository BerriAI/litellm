# litellm_team Resource

Manages a team configuration in LiteLLM. Teams allow you to group users and manage their access to models and usage limits.

## Example Usage

### Basic Team Configuration

```hcl
resource "litellm_team" "engineering" {
  team_alias = "engineering-team"
  models     = ["gpt-4-proxy", "claude-2"]
  max_budget = 1000.0
}
```

### Team with a Custom ID

```hcl
resource "litellm_team" "platform" {
  team_id    = "platform-team"
  team_alias = "platform"
  models     = ["gpt-4-proxy"]
}
```

### Team with Comprehensive Configuration

```hcl
resource "litellm_team" "advanced_team" {
  team_alias      = "ai-research-team"
  organization_id = "org_123456"
  models          = ["gpt-4-proxy", "claude-2", "gpt-3.5-turbo"]

  # Budget and rate limiting
  max_budget      = 1000.0
  soft_budget     = 800.0
  budget_duration = "1mo"
  tpm_limit       = 500000
  rpm_limit       = 5000
  blocked         = false

  # Who gets paged when spend crosses soft_budget
  soft_budget_alerting_emails = ["finops@example.com"]

  # Tags for spend tracking and tag-based routing
  tags = ["team:ai-research", "environment:production"]

  # Team member permissions
  team_member_permissions = [
    "create_key",
    "delete_key",
    "view_spend",
    "edit_team"
  ]

  # Metadata for organization
  metadata = {
    department = "Engineering"
    project    = "AI Research"
    cost_center = "R&D-001"
  }
}
```

### Team with Model Dependencies

```hcl
# First create models
resource "litellm_model" "gpt4" {
  model_name          = "gpt-4-proxy"
  custom_llm_provider = "openai"
  base_model          = "gpt-4"
  model_api_key       = var.openai_api_key
}

resource "litellm_model" "claude" {
  model_name          = "claude-proxy"
  custom_llm_provider = "anthropic"
  base_model          = "claude-3-sonnet-20240229"
  model_api_key       = var.anthropic_api_key
}

# Then create team with access to these models
resource "litellm_team" "model_dependent_team" {
  team_alias = "model-users"
  models = [
    litellm_model.gpt4.model_name,
    litellm_model.claude.model_name
  ]
  
  max_budget      = 500.0
  budget_duration = "1mo"
  
  team_member_permissions = [
    "view_spend"
  ]
}
```

### Team with Concurrent Budget Windows

```hcl
resource "litellm_team" "budget_windows" {
  team_alias = "budget-windows"
  max_budget = 1000.0

  budget_limits = [
    { budget_duration = "1d", max_budget = 10.0 },
    { budget_duration = "1mo", max_budget = 50.0 },
  ]
}
```

The team has a lifetime cap of $1,000 and separate daily and monthly caps.

### Team with Scoped Router Fallbacks

```hcl
resource "litellm_team" "engineering" {
  team_alias = "engineering"
  models     = ["gpt-4", "gpt-4o", "claude-3-5-sonnet"]

  router_settings_fallbacks {
    model           = "gpt-4"
    fallback_models = ["gpt-4o", "claude-3-5-sonnet"]
  }
}
```

### Team with Per-Member Model Budgets

```hcl
resource "litellm_team" "engineering" {
  team_alias = "engineering"
  models     = ["claude-opus", "claude-sonnet"]

  # Each member may spend $500 a day in total
  team_member_budget          = 500
  team_member_budget_duration = "1d"

  # ...of which at most $400 on Opus. Past that, Sonnet keeps working.
  team_member_model_max_budget = jsonencode({
    "claude-opus" = { budget_limit = 400, time_period = "1d" }
  })
}
```

### Clearing Limits vs. Preserving UI-Managed Values

Budget, limit, and model attributes on `litellm_team` are optional and computed. Omitting an attribute leaves whatever value the proxy currently holds untouched, with no diff on future plans. Setting a numeric limit to `0` sends `0` to the proxy. To explicitly clear a limit or budget on the proxy, list the attribute name in `clear_fields` (or set collection attributes to `[]` or `{}`):

```hcl
resource "litellm_team" "engineering" {
  team_alias = "engineering"

  # Explicitly clear these limits on the proxy while leaving other omitted fields
  # (such as models managed in the Admin UI) untouched.
  clear_fields = ["tpm_limit", "rpm_limit", "max_budget", "budget_duration"]
}
```

## Argument Reference

The following arguments are supported:

* `team_id` - (Optional) A stable, human-readable ID for the team (for example `platform-team`). If omitted, the provider generates a random UUID. Changing this forces a new team to be created.

* `team_alias` - (Required) A human-readable identifier for the team.

* `organization_id` - (Optional) The ID of the organization this team belongs to.

* `models` - (Optional) List of model names that this team can access.

* `metadata` - (Optional) A map of string metadata key-value pairs associated with the team. `tags` and `soft_budget_alerting_emails` are stored by the proxy under metadata but are managed through their own attributes below, not this map. Only declared keys are tracked in `metadata`; undeclared keys are exposed in `server_metadata`. Updates send only the declared keys (and `null` for keys removed from configuration) as an RFC 7386 merge patch via `PATCH /team/{team_id}` (proxy v1.100.0+), falling back to `POST /team/update` on older proxies or when a caller lacks route access to `PATCH /team/{team_id}` so undeclared server metadata is preserved.
* `logging_callback` - (Optional, repeatable) Logging callback managed by Terraform. Requires Terraform 1.11 or later.

* `tags` - (Optional) List of tags applied to the team, used for [spend tracking](https://docs.litellm.ai/docs/proxy/enterprise#tracking-spend-for-custom-tags) and [tag-based routing](https://docs.litellm.ai/docs/proxy/tag_routing).

* `blocked` - (Optional) Whether the team is blocked from making requests. Default is `false`.

* `tpm_limit` - (Optional) Team-wide tokens per minute limit.

* `rpm_limit` - (Optional) Team-wide requests per minute limit.

* `max_budget` - (Optional) Maximum budget allocated to the team.

* `soft_budget` - (Optional) Spend threshold at which the proxy sends a soft budget alert without blocking requests.

* `soft_budget_alerting_emails` - (Optional) List of email addresses notified when the team's spend crosses `soft_budget`.

* `budget_duration` - (Optional) Duration for the budget cycle. Valid values are:
  * `daily`
  * `weekly`
  * `monthly`
  * `yearly`

* `budget_limits` - (Optional) List of concurrent team budget windows. Each entry requires a `budget_duration` (for example `1d` or `1mo`) and a `max_budget` in USD. The proxy manages each window's reset time. Set it to `[]` or include `"budget_limits"` in `clear_fields` to clear the windows. Omitting it leaves the proxy value unchanged.

* `team_member_permissions` - (Optional) List of permissions granted to team members. This controls what actions team members can perform within the team context.

* `model_aliases` - (Optional) Map of alias names to model names, letting the team call models under stable alias names.

* `guardrails` - (Optional) List of guardrails applied to every request made by this team.

* `prompts` - (Optional) List of prompt IDs the team is allowed to use.

* `team_member_budget` - (Optional) Budget (in USD) applied to each individual team member.

* `team_member_budget_duration` - (Optional) Reset cycle for the per-member budget (e.g. `30d`, `1mo`).

* `team_member_rpm_limit` - (Optional) Requests per minute limit applied to each individual team member.

* `team_member_tpm_limit` - (Optional) Tokens per minute limit applied to each individual team member.

* `team_member_key_duration` - (Optional) Lifetime for keys created by team members (e.g. `1d`, `1w`).

* `team_member_model_max_budget` - (Optional) JSON string of per-model budgets applied to each individual team member, e.g. `jsonencode({"claude-opus" = {budget_limit = 400, time_period = "1d"}})`. Each model maps to an object with `budget_limit` (or `max_budget`) and `time_period` (or `budget_duration`). The proxy rejects `tpm_limit` and `rpm_limit` on team budgets, so the provider rejects them at plan time. A member who reaches a model's cap is blocked on that model only and can keep calling the team's other models until `team_member_budget` runs out. The key is matched against the model name on the request, so for a router alias the cap applies to the alias, not the model the router picks. Set it to `"{}"` or include `"team_member_model_max_budget"` in `clear_fields` to clear every per-model member budget. Requires a LiteLLM Enterprise license on the proxy, and a proxy that includes [#43887](https://github.com/BerriAI/litellm/pull/43887). Older proxies, including v1.105.0 and v1.106.0-rc.1, accept the field but silently drop it, so every plan shows a diff.

* `model_rpm_limit` - (Optional) Map of model name to requests per minute limit for that model.

* `model_tpm_limit` - (Optional) Map of model name to tokens per minute limit for that model.

* `clear_fields` - (Optional) Set of team budget, limit, or model attribute names to explicitly clear on the proxy (`tpm_limit`, `rpm_limit`, `max_budget`, `soft_budget`, `budget_duration`, `budget_limits`, `models`, `team_member_budget`, `team_member_budget_duration`, `team_member_rpm_limit`, `team_member_tpm_limit`, `team_member_key_duration`, `team_member_model_max_budget`, `model_rpm_limit`, or `model_tpm_limit`). An attribute listed here cannot also be configured in the same resource block. Omitting an attribute without listing it in `clear_fields` preserves the value managed outside Terraform.

* `allowed_passthrough_routes` - (Optional) List of pass-through routes this team is allowed to call.

* `rpm_limit_type` - (Optional) How the RPM limit is enforced: `guaranteed_throughput` or `best_effort_throughput`. Changing this forces a new team to be created.

* `tpm_limit_type` - (Optional) How the TPM limit is enforced: `guaranteed_throughput` or `best_effort_throughput`. Changing this forces a new team to be created.

* `mcp_tool_search_ranking` - (Optional) MCP tool-search ranking method, `keyword` or `embedding`.
* `mcp_tool_search_embedding_model` - (Optional) Embedding model used for MCP tool-search ranking.
* `model_batch_enqueued_token_limit` - (Optional) Map of model names to positive integer batch enqueued-token allocations. Omit to preserve the current allocations, or set `{}` to clear them.

* `router_settings_fallbacks` - (Optional, repeatable) Team-scoped model fallback rules stored under `router_settings.fallbacks`. Updating or removing this block merges against the team's current `router_settings` from `/team/info` so other keys in `router_settings` are preserved. Each block supports:
  * `model` - (Required) Primary model name to configure fallbacks for.
  * `fallback_models` - (Required) Ordered list of at least one fallback model name.
## Logging callbacks

```hcl
resource "litellm_team" "example" {
  team_alias = "logging-example"

  logging_callback {
    callback_name = "langfuse"
    callback_vars_wo = jsonencode({
      langfuse_public_key = var.langfuse_public_key
      langfuse_secret_key = var.langfuse_secret_key
    })
    callback_vars_wo_version = 1
  }
}
```

Set `callback_name` to the proxy callback name. `callback_type` accepts `success`, `failure`, or `success_and_failure` (the default). `callback_vars_wo` is a write-only JSON object with string values. Use `jsonencode({})` for callbacks without variables. Terraform does not save the value in plans or state. Bump `callback_vars_wo_version` when the values change, since Terraform cannot detect changes to the variables themselves. Use sensitive, ephemeral Terraform variables for secret inputs rather than hardcoding values.

Terraform manages only the team callbacks you declare, matching them by name and type. Refresh does not add other callbacks to the managed blocks, and rotating or removing managed callbacks leaves the others on the team. If you remove every block, Terraform removes only the callbacks it managed.

To migrate, remove `metadata.logging` from your configuration and declare the blocks instead. If you previously stored secret values in metadata, rotate them and review access to old plans, state, and logs.

## Attribute Reference

In addition to the arguments above, the following attributes are exported:

* `id` - The unique identifier for the team, equal to `team_id`.
* `server_metadata` - Read-only map of metadata stored by the proxy, including entries not declared in `metadata`. Entries already exposed as their own attributes and `team_member_budget_id` are omitted and non-string values are JSON encoded. Callback variable values and legacy string-valued callback configurations are omitted.

## Import

Teams can be imported using the team ID:

```shell
terraform import litellm_team.engineering <team-id>
```

Note: Unless `team_id` is set, the team ID is generated when the team is created and is different from the `team_alias`.

## Note on Team Members

Team members are managed through the separate `litellm_team_member` resource. This allows for more granular control over team membership and permissions. See the `litellm_team_member` resource documentation for details on managing team members.
