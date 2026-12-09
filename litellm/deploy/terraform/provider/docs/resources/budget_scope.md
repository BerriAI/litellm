# litellm_budget_scope Resource

Manages a budget scope on the LiteLLM proxy. A budget scope limits what a team spends, optionally only on some AI tools (such as Codex, Cursor, or Claude Code) or for some members, and can give every member their own budget. Requires an admin key.

## Example Usage

```hcl
resource "litellm_budget_scope" "codex_per_member" {
  team_id         = litellm_team.engineering.id
  ai_tools        = ["codex"]
  per_member      = true
  max_budget      = 50.0
  budget_duration = "1mo"
}

resource "litellm_budget_scope" "shared" {
  team_id   = litellm_team.engineering.id
  budget_id = litellm_budget.engineering.id
}
```

## Argument Reference

- `team_id` (Required) - Team whose requests the scope limits
- `org_id` (Optional) - Organization the team belongs to. When set, the scope is stored under the organization
- `ai_tools` (Optional) - Set of AI tools the scope applies to, e.g. `codex`, `cursor`, or `claude-code`. The scope applies to every request of the team when unset
- `user_ids` (Optional) - Set of team members the scope applies to. The scope applies to every member when unset. Cannot be combined with `per_member`
- `per_member` (Optional) - When `true`, every team member gets their own budget of this size instead of one budget shared by the team. Defaults to `false`
- `budget_id` (Optional) - Existing budget to link. Conflicts with `max_budget` and `budget_duration`
- `max_budget` (Optional) - Spend limit in USD for each budget window. Required with `budget_duration` unless `budget_id` is set
- `budget_duration` (Optional) - UTC budget window, 1 to 999 days or weeks (`1d`, `7d`, `2w`), `1mo`, or `12mo`

When `max_budget` and `budget_duration` are set, the proxy creates the budget and `budget_id` shows the one it made. Changing `team_id`, `org_id`, `ai_tools`, `user_ids`, or `per_member` gives the scope a new ID on the proxy, and the resource follows it in place.

## Attribute Reference

- `id` - The scope ID

## Import

Budget scopes can be imported using the scope ID:

```shell
terraform import litellm_budget_scope.codex_per_member <scope-id>
```
