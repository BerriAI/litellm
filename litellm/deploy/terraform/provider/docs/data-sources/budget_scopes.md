# litellm_budget_scopes Data Source

Retrieves the budget scopes on the LiteLLM proxy, optionally filtered by team or organization. Requires an admin key.

## Example Usage

```hcl
data "litellm_budget_scopes" "engineering" {
  team_id = litellm_team.engineering.id
}

output "scope_ids" {
  value = data.litellm_budget_scopes.engineering.ids
}
```

## Argument Reference

- `team_id` (Optional) - Only return scopes for this team
- `org_id` (Optional) - Only return scopes for this organization

## Attribute Reference

- `ids` - IDs of the matching budget scopes
- `scopes` - Matching budget scopes. Each entry has the same attributes as the `litellm_budget_scope` data source, including `scope_id`
