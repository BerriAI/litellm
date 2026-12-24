# litellm_team_member Resource

Manages individual team member configurations in LiteLLM. This resource allows you to add, update, and remove team members with specific permissions and budget limits.

## Example Usage

```hcl
resource "litellm_team_member" "engineer" {
  team_id            = litellm_team.engineering.id
  user_id            = "user_3"
  user_email         = "engineer@example.com"
  role               = "user"
  max_budget_in_team = 200.0
}
```

## Argument Reference

The following arguments are supported:

* `team_id` - (Required) The ID of the team this member belongs to.

* `user_id` - (Required) Unique identifier for the user.

* `user_email` - (Required) Email address of the user.

* `role` - (Required) The role of the team member. Valid values are:
  * `org_admin`
  * `internal_user`
  * `internal_user_viewer`
  * `admin`
  * `user`

* `max_budget_in_team` - (Optional) Maximum budget allocated to this team member within the team's budget. When omitted, no member budget is sent and the member falls back to the team's own limits, which are the team budget and the team's `team_member_budget` when one is set. An explicit `0` blocks the member, and removing the argument clears the member budget. Clearing relies on `/team/member_update` treating `null` as a clear, which the LiteLLM proxy does from v1.90.0. A member created without this argument by an earlier provider version still hold a $0 budget that Terraform cannot see, so set `max_budget_in_team`, apply, and remove it again to clear it.

## Attribute Reference

In addition to the arguments above, the following attributes are exported:

* `id` - The unique identifier for the team member configuration. This is typically a composite of the team_id and user_id.
* `max_budget_in_team_configured` - Whether `max_budget_in_team` is set in the configuration, which is how the provider tells an omitted budget from an explicit `0`. Refresh sets it to `false` when the configuration sets a budget and the proxy has none for the member, so the next plan writes the budget back.

## Import

Team members can be imported using the format `team_id:user_id`:

```shell
terraform import litellm_team_member.engineer <team_id>:<user_id>
```

Note: The team_id and user_id should match the values used in the resource configuration.

## Security Note

Ensure that sensitive information such as user emails and IDs are handled securely. It's recommended to use variables or a secure secret management solution rather than hardcoding these values in your Terraform configuration files.
