# litellm_organization Resource

Manages an organization and its budget on the LiteLLM proxy.

## Example Usage

```hcl
resource "litellm_organization" "example" {
  organization_alias = "example"
  model_max_budget = jsonencode({
    "example-model" = { budget_limit = 50, time_period = "30d" }
  })
}
```

## Budget arguments

Set `budget_id` to attach an existing budget. Only a proxy admin can change this association. On create, the proxy uses the existing budget as-is when you pass its ID.

Set `model_max_budget` to a JSON object keyed by model name. Set it to `jsonencode({})` to clear the per-model budgets. Updating this field changes the attached budget, so other organizations sharing that budget can also be affected.
