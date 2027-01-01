# litellm_key Resource

Manages a LiteLLM API key.

## Example Usage

```hcl
resource "litellm_key" "example" {
  models               = ["gpt-3.5-turbo", "gpt-4"]
  max_budget           = 100.0
  user_id              = "user123"
  team_id              = "team456"
  max_parallel_requests = 5
  metadata             = {
    "environment" = "production"
  }
  tpm_limit            = 1000
  rpm_limit            = 60
  budget_duration      = "monthly"
  allowed_cache_controls = ["no-cache", "max-age=3600"]
  soft_budget          = 80.0
  key_alias            = "prod-key-1"
  duration             = "30d"
  aliases              = {
    "gpt-3.5-turbo" = "chatgpt"
  }
  config               = {
    "default_model" = "gpt-3.5-turbo"
  }
  permissions          = {
    "can_create_keys" = "true"
  }
  model_max_budget     = jsonencode({
    "gpt-4" = {
      budget_limit = 50.0
      time_period  = "30d"
    }
  })
  model_rpm_limit      = {
    "gpt-3.5-turbo" = 30
  }
  model_tpm_limit      = {
    "gpt-4" = 500
  }
  guardrails           = ["content_filter", "token_limit"]
  blocked              = false
  tags                 = ["production", "api"]
}
```

## Argument Reference

The following arguments are supported:

* `models` - (Optional) List of models that can be used with this key. This restricts the key to only use the specified models.

* `max_budget` - (Optional) Maximum budget for this key. This sets an upper limit on the total spend allowed for this key.

* `user_id` - (Optional) User ID associated with this key. This links the key to a specific user in the LiteLLM system.

* `team_id` - (Optional) Team ID associated with this key. This links the key to a specific team in the LiteLLM system.

* `max_parallel_requests` - (Optional) Maximum number of parallel requests allowed for this key. This helps in controlling concurrent usage.

* `metadata` - (Optional) Metadata associated with this key. This can be used to store additional, custom information about the key.
* `logging_callback` - (Optional, repeatable) Logging callback managed by Terraform. Requires Terraform 1.11 or later.

* `tpm_limit` - (Optional) Tokens per minute limit for this key. This sets a rate limit based on the number of tokens processed.

* `rpm_limit` - (Optional) Requests per minute limit for this key. This sets a rate limit based on the number of API calls.

* `budget_duration` - (Optional) Duration for the budget (e.g., "monthly", "weekly"). This defines the time period for which the `max_budget` applies.

* `allowed_cache_controls` - (Optional) List of allowed cache control directives. This can be used to control caching behavior for requests made with this key.

* `soft_budget` - (Optional) Soft budget limit for this key. This can be used to set a warning threshold before reaching the `max_budget`.

* `key_alias` - (Optional) Alias for this key. This provides a human-readable identifier for the key.

* `duration` - (Optional) How long the key stays valid, e.g. "30d" or "12h". The proxy stores this as an absolute `expires` timestamp. Changing the value resets the expiry to the time of the update plus the new duration; removing it from the configuration leaves the current expiry in place.

* `aliases` - (Optional) Map of model aliases. This allows you to create custom names for models when using this key.

* `config` - (Optional) Configuration options for this key. This can be used to set key-specific settings.

* `permissions` - (Optional) Permissions associated with this key. This defines what actions are allowed with this key.

* `model_max_budget` - (Optional) JSON string of per-model budget config, e.g. `jsonencode({"gpt-4" = {budget_limit = 50.0, time_period = "30d"}})`. Each model maps to an object with `budget_limit` (or `max_budget`), `time_period` (or `budget_duration`), `tpm_limit` and `rpm_limit`.

* `model_rpm_limit` - (Optional) Requests per minute limit per model. This allows setting different RPM limits for each model.

* `model_tpm_limit` - (Optional) Tokens per minute limit per model. This allows setting different TPM limits for each model.

* `guardrails` - (Optional) List of guardrails applied to this key. This can be used to enforce certain safety or quality checks.

* `blocked` - (Optional) Whether this key is blocked. If set to true, the key will be unable to make any requests.

* `tags` - (Optional) List of tags associated with this key. This can be used for organization and filtering of keys.

* `budget_id` - (Optional) ID of a shared budget (created via `litellm_budget`) to attach to this key.

* `enforced_params` - (Optional) List of request parameters that callers must supply when using this key (for example `user`).

* `allowed_routes` - (Optional) List of proxy routes this key is allowed to call.

* `allowed_ips` - (Optional) List of client IPv4 or IPv6 addresses and CIDR ranges allowed to use this key. Omit on update to keep the stored list, or set to `[]` to send an empty list and clear the restriction (proxy admin only).

* `allowed_passthrough_routes` - (Optional) List of pass-through routes this key is allowed to call.

* `rpm_limit_type` - (Optional) How the RPM limit is enforced. One of `guaranteed_throughput`, `best_effort_throughput` or `dynamic`.

* `tpm_limit_type` - (Optional) How the TPM limit is enforced. One of `guaranteed_throughput`, `best_effort_throughput` or `dynamic`.

* `prompts` - (Optional) List of prompt IDs this key is allowed to use.

* `organization_id` - (Optional) ID of the organization this key belongs to.

* `project_id` - (Optional) ID of the project this key belongs to. Changing this forces a new key to be created.

* `mcp_tool_search_ranking` - (Optional) MCP tool-search ranking method, `keyword` or `embedding`.
* `mcp_tool_search_embedding_model` - (Optional) Embedding model used for MCP tool-search ranking.
* `mcp_servers` - (Optional) List of MCP server IDs this key is allowed to access (stored under `object_permission.mcp_servers`). Omit to keep the current list on update, or set to `[]` to clear it.
* `mcp_auth_profiles` - (Optional, Forces new resource) Map of MCP server ID to named authentication account ID (stored under `object_permission.mcp_auth_profiles`). Every server ID in this map must also be listed in `mcp_servers`. Requires a proxy admin key. Omit to preserve grants configured outside Terraform; changing an explicit value forces a new key.
* `lens_enabled` - (Optional) Set to `"true"` or `"false"` to override Lens collection for the key. Set to `"inherit"` to use the team default. Omit to leave the current setting unchanged.

## Attribute Reference

In addition to all arguments above, the following attributes are exported:

* `key` - The generated API key. This is the actual key value that will be used for authentication.

* `server_metadata` - Read-only map of metadata stored by the proxy, including entries not declared in `metadata`. Entries already exposed as their own attributes are omitted and non-string values are JSON encoded. Callback variable values and legacy string-valued callback configurations are omitted.

* `spend` - The current spend for this key. This reflects the total amount spent using this key so far.

## Logging callbacks

```hcl
resource "litellm_key" "example" {
  key_alias = "logging-example"

  logging_callback {
    callback_name = "langfuse"
    callback_type = "success_and_failure"
    callback_vars_wo = jsonencode({
      langfuse_public_key = var.langfuse_public_key
      langfuse_secret_key = var.langfuse_secret_key
    })
    callback_vars_wo_version = 1
  }
}
```

Set `callback_name` to the proxy callback name. `callback_type` accepts `success`, `failure`, or `success_and_failure` (the default). `callback_vars_wo` is a write-only JSON object with string values. Use `jsonencode({})` for callbacks without variables. Terraform does not save the value in plans or state. Bump `callback_vars_wo_version` when the values change, since Terraform cannot detect changes to the variables themselves. Use sensitive, ephemeral Terraform variables for secret inputs rather than hardcoding values.

Terraform manages only the key callbacks you declare, matching them by name and type. Refresh does not add other callbacks to the managed blocks, and rotating or removing managed callbacks leaves the others on the key. If you remove every block, Terraform removes only the callbacks it managed. The key can inherit team logging again only when no key callbacks remain.

To migrate, remove `metadata.logging` from your configuration and declare the blocks instead. If you previously stored secret values in metadata, rotate them and review access to old plans, state, and logs.

## State Management

Recent updates have improved how the Key resource manages its state. The provider now ensures that all non-zero and non-empty values are correctly persisted in the Terraform state file. This means that any value you set will be accurately reflected in your state, preventing unnecessary updates and ensuring consistency between your configuration and the actual resource state.

## Import

LiteLLM keys can be imported using the `id`, e.g.,

```
$ terraform import litellm_key.example 12345
```

This allows you to import existing keys into your Terraform state, enabling management of keys that were created outside of Terraform.
