# litellm_customer Data Source

Retrieves information about a single LiteLLM customer (end-user) via `GET /customer/info`.

## Example Usage

```hcl
data "litellm_customer" "enterprise" {
  user_id = "enterprise-prod-customer"
}

output "enterprise_spend" {
  value = data.litellm_customer.enterprise.spend
}
```

## Argument Reference

* `user_id` - (Required) Unique identifier of the customer (end-user) to look up.

## Attribute Reference

* `id` - The customer's `user_id`.
* `alias` - Human-friendly alias for the customer.
* `blocked` - Whether requests are blocked for this customer.
* `spend` - Current spend in USD for this customer.
* `allowed_model_region` - Allowed model region for this customer.
* `default_model` - Default model for this customer.
* `models` - List of models this customer is allowed to call.
* `budget_id` - ID of the budget attached to this customer.
* `max_budget` - Maximum budget in USD from the attached budget.
* `soft_budget` - Soft budget in USD from the attached budget.
* `max_parallel_requests` - Maximum concurrent requests from the attached budget.
* `tpm_limit` - Maximum tokens per minute from the attached budget.
* `rpm_limit` - Maximum requests per minute from the attached budget.
* `tpd_limit` - Maximum tokens per day from the attached budget.
* `budget_duration` - Budget reset period from the attached budget.
* `budget_reset_at` - Datetime when the customer's budget resets.
* `object_permission_id` - Server-assigned identifier for the customer's object permissions.
* `object_permission` - JSON object string of customer-specific object permissions.
