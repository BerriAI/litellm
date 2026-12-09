# litellm_budget_scope Data Source

Retrieves one budget scope from the LiteLLM proxy, with its spend in the current budget window. Requires an admin key.

## Example Usage

```hcl
data "litellm_budget_scope" "codex" {
  scope_id = litellm_budget_scope.codex_per_member.id
}

output "codex_spend_by_user" {
  value = data.litellm_budget_scope.codex.by_user
}
```

## Argument Reference

- `scope_id` (Required) - ID of the budget scope to retrieve

## Attribute Reference

- `team_id` - Team whose requests the scope limits
- `org_id` - Organization the scope is stored under, if any
- `ai_tools` - AI tools the scope applies to
- `user_ids` - Team members the scope applies to
- `per_member` - Whether every team member gets their own budget
- `budget_id` - Budget the scope is linked to
- `max_budget` - Spend limit in USD for each budget window
- `budget_duration` - UTC budget window
- `spend` - Spend in USD in the current budget window
- `by_user` - Current-window spend in USD per team member, for `per_member` scopes
- `resets_at` - When the current budget window ends
