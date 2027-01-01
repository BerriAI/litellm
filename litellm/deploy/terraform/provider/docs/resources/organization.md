# litellm_organization Resource

Manages an organization and its budget on the LiteLLM proxy.

## Example Usage

```hcl
resource "litellm_organization" "example" {
  organization_alias = "example"
  max_budget         = 100.0
  model_max_budget = jsonencode({
    "example-model" = { budget_limit = 50, time_period = "30d" }
  })
  max_budget_alert_emails = jsonencode({
    "50"  = ["finance@example.com"]
    "100" = ["ops@example.com"]
  })
}
```

## Budget arguments

Set `budget_id` to attach an existing budget. Only a proxy admin can change this association. On create, the proxy uses the existing budget as-is when you pass its ID.

Set `model_max_budget` to a JSON object keyed by model name. Set it to `jsonencode({})` to clear the per-model budgets. Updating this field changes the attached budget, so other organizations sharing that budget can also be affected.

Set `max_budget_alert_emails` to a JSON object mapping whole-number percentages from `"1"` to `"100"` to recipient email lists. LiteLLM sends these alerts under organization metadata when organization spend crosses each threshold of a positive `max_budget`. Omitting this field on update leaves existing alert thresholds unchanged on the proxy.
