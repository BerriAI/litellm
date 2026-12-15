# litellm_customers Data Source

Lists LiteLLM customers (end-users) via `GET /customer/list`, with optional pagination and search filtering.

## Example Usage

```hcl
data "litellm_customers" "all" {
  page      = 1
  page_size = 50
}

data "litellm_customers" "enterprise" {
  search = "enterprise"
}

output "customer_ids" {
  value = data.litellm_customers.all.ids
}
```

## Argument Reference

* `page` - (Optional) Page number to retrieve (1-indexed). Defaults to `1`.
* `page_size` - (Optional) Number of customers per page (`1` to `100`). Defaults to `50`.
* `search` - (Optional) Case-insensitive search filter matching customer `user_id` or `alias`.

## Attribute Reference

* `ids` - List of customer `user_id` values returned by the query.
* `customers` - List of customer objects, each exporting `user_id`, `alias`, `blocked`, `spend`, `allowed_model_region`, `default_model`, `models`, `budget_id`, `max_budget`, `soft_budget`, `max_parallel_requests`, `tpm_limit`, `rpm_limit`, `tpd_limit`, `budget_duration`, `budget_reset_at`, `object_permission_id`, and `object_permission`.
