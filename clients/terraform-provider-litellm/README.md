# terraform-provider-litellm

Terraform provider for the LiteLLM gateway management API (`/admin/v1`), built on
`terraform-plugin-framework` (protocol 6).

## Provider

```hcl
provider "litellm" {
  endpoint       = "https://gateway.example.com"   # https, or http on a loopback IP literal
  api_key        = var.litellm_api_key             # sensitive; or LITELLM_API_KEY
  ca_bundle_file = "/etc/ssl/internal-ca.pem"      # optional, only adds trust
}
```

* `api_key` is a ServiceAccount key with the `admin:write` scope. `LITELLM_API_KEY` is the only
  environment variable the provider reads, as the fallback of `api_key`.
* There is no attribute that skips certificate verification.
* Updates send `If-Match` with the version read from the gateway; a concurrent change is reported as a
  `version_conflict` error, never overwritten. Creates send an `Idempotency-Key` that one create call
  reuses across retries.

## Resources

`litellm_organization`, `litellm_team`, `litellm_project`, `litellm_user`, `litellm_membership`,
`litellm_service_account`, `litellm_tag`, `litellm_limit_policy_template`, `litellm_model_group`,
`litellm_deployment`, `litellm_routing_defaults`, `litellm_price_override`, `litellm_credential`,
`litellm_key`, `litellm_grant`, `litellm_access_group`, `litellm_jwt_key_mapping`,
`litellm_mcp_server`, `litellm_search_tool`, `litellm_sandbox_profile`, `litellm_sandbox_tool`,
`litellm_integration`, `litellm_guardrail`, `litellm_policy`, `litellm_policy_attachment`,
`litellm_prompt`, `litellm_agent`, `litellm_alert_channel`, `litellm_alert_route`, `litellm_router_profile`,
`litellm_model_group_fallbacks`, `litellm_model_group_routing_policy`, `litellm_model_group_cache_policy`,
`litellm_access_group_members`.

Data sources: `litellm_model_group`, `litellm_organization`, `litellm_team`, `litellm_credential`,
`litellm_vector_store` (read-only: the admin API has no create)
(by `id`, or by a unique `name`).

`litellm_router_profile` and `litellm_vector_store` need routes of branches not yet merged (see the repository ledger).

### Rules every resource follows

* Free-form objects are JSON strings (`*_json`, build them with `jsonencode`). The configured value
  is authoritative: a refresh does not replace it, because the gateway masks secrets.
* Secrets (`litellm_credential.payload_json`, `litellm_mcp_server.auth_json`, header maps, the
  `litellm_key.secret`) are `Sensitive` and are never read back. A credential is referenced by
  `credential_id` everywhere else; inline credential fields in JSON attributes are refused.
* `litellm_key.secret` is set once, when the key is created. An import never has it. `blocked = true`
  blocks the key; destroying the key revokes it (the key route has no DELETE).
* `litellm_team.blocked` replaces the team block action; `litellm_membership` replaces the member-add
  actions.
* Import by id; `litellm_membership` by `organization/<org id>/<id>` or `team/<team id>/<id>`;
  `litellm_price_override` by `<key>` or `<org id>|<key>`.

## Tests

```sh
go test ./...                                   # unit tests, no gateway
TF_ACC=1 LITELLM_TF_ACC_BASE_URL=... LITELLM_TF_ACC_API_KEY=... go test ./internal/acceptance/...
```

The acceptance tests are started by the repository test suite (`client::terraform`).
