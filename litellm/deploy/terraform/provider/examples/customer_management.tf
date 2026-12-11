terraform {
  required_providers {
    litellm = {
      source = "BerriAI/litellm"
    }
  }
}

variable "litellm_api_base" {
  type        = string
  description = "Base URL of the LiteLLM Proxy server"
  default     = "http://localhost:4000"
}

variable "litellm_api_key" {
  type        = string
  description = "LiteLLM Proxy master key or admin API key"
  sensitive   = true
}

provider "litellm" {
  api_base = var.litellm_api_base
  api_key  = var.litellm_api_key
}

resource "litellm_budget" "customer_tier" {
  budget_id             = "customer-enterprise-tier"
  max_budget            = 500.0
  soft_budget           = 400.0
  max_parallel_requests = 20
  tpm_limit             = 100000
  rpm_limit             = 500
  budget_duration       = "30d"
}

resource "litellm_customer" "enterprise" {
  user_id              = "enterprise-customer-1"
  alias                = "Enterprise Customer One"
  blocked              = false
  allowed_model_region = "us"
  default_model        = "gpt-4o"
  models               = ["gpt-4o", "claude-3-5-sonnet"]
  budget_id            = litellm_budget.customer_tier.budget_id
}

resource "litellm_customer" "inline_budget" {
  user_id         = "inline-budget-customer-1"
  alias           = "Inline Budget Customer"
  blocked         = false
  max_budget      = 100.0
  soft_budget     = 80.0
  tpm_limit       = 50000
  rpm_limit       = 100
  budget_duration = "30d"
  models          = ["gpt-4o"]
}

data "litellm_customer" "enterprise_lookup" {
  user_id = litellm_customer.enterprise.user_id
}

data "litellm_customers" "all" {
  page      = 1
  page_size = 50
  depends_on = [
    litellm_customer.enterprise,
    litellm_customer.inline_budget,
  ]
}

output "enterprise_customer_id" {
  value = litellm_customer.enterprise.id
}

output "enterprise_customer_budget_id" {
  value = data.litellm_customer.enterprise_lookup.budget_id
}

output "all_customer_ids" {
  value = data.litellm_customers.all.ids
}
