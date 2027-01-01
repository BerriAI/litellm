# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

Up to `0.4.0` the provider had its own version line, cut from the headings in
this file. It now ships at the **LiteLLM version**, on every LiteLLM release
channel, built from the same commit as the proxy (see `RELEASING.md`). The
headings below no longer drive a release; they record what changed and which
LiteLLM line first carried it. A change that breaks existing configurations
or state must be called out loudly here, because the version number can no
longer signal it.

## [Unreleased]

### Changed

- **team, key**: `litellm_team` budget, limit, and model attributes (`tpm_limit`, `rpm_limit`, `max_budget`, `soft_budget`, `budget_duration`, `budget_limits`, `models`, `team_member_budget`, `team_member_budget_duration`, `team_member_rpm_limit`, `team_member_tpm_limit`, `team_member_key_duration`, `team_member_model_max_budget`, `model_rpm_limit`, and `model_tpm_limit`) now inspect raw Terraform configuration so explicit `0` values are sent on create and update, omitted attributes preserve UI-managed values with no perpetual diff, and `clear_fields` explicitly clears listed attributes on `/team/update` and in state. `litellm_key` now uses the same raw-configuration check for numeric limits (`max_budget`, `soft_budget`, `tpm_limit`, `rpm_limit`, and `max_parallel_requests`) so explicit `0` values are sent.

### Fixed

- **team_member, team_member_add**: The first apply after upgrading from a provider version without `max_budget_in_team_configured` no longer sends `/team/member_update` for every member with a budget. State written by the older version has no value for that attribute, and storing it was treated as a changed budget, so each member was written back to the configured settings, which undid budget and role edits made outside Terraform and restarted budget windows. The first apply now only records the attribute, and members are written only when a setting really changed. A member whose configuration sets `max_budget_in_team = 0` is still written on that first apply, because older state cannot tell an explicit `0` from an omitted budget
- **tag**: A limit added to a `litellm_tag` whose configuration sets `budget_id` to the ID of the budget the proxy created for that tag is planned and applied again. The provider treated every configured `budget_id` as a shared budget, so the new limit was dropped and Terraform reported `No changes`. The new computed `owns_budget` attribute records that the proxy created the budget for the tag, and limits are only left out of the plan for a budget the tag links. A tag whose state was written by an earlier provider version has no `owns_budget`, so it is still treated as linking a shared budget while `budget_id` is set; leave `budget_id` out of that tag's configuration to add a limit
- **tag**: A `litellm_tag` that links an existing budget through `budget_id` no longer writes its own limits (`max_budget`, `soft_budget`, `max_parallel_requests`, `tpm_limit`, `rpm_limit`, `budget_duration`, `model_max_budget`) into that shared budget when the budget does not hold them. The plan stays empty, as it did before the tag read its budget back, so a `litellm_budget` managing the same budget no longer plans to remove the limit on every run and an unlicensed proxy no longer rejects every apply with a 400 for `model_max_budget`. `budget_id` and `model_max_budget` are no longer computed, so `count` and `for_each` can depend on them again; a tag that leaves them out still keeps the proxy's value in state without a diff. The ID of a budget the proxy creates for a tag's first inline limit is therefore in state after that apply instead of being planned as known after apply. `model_max_budget = "null"` no longer plans a change on every run
- **team_member**: Removing a `litellm_team_member` whose `user_email` is empty no longer sends that empty email to `/team/member_delete`. The proxy removes every member whose stored email equals the one in the request, so a teammate stored with an empty email was removed from the team too, along with their team keys and team spend. The member is now removed by `user_id` alone when no email is set
- **team_member, team_member_add**: A create no longer fails when `/team/info` cannot be read right after the members were added. The failed create tainted the resource, and the next apply removed and re-added every member, which reset their team spend. Refresh also leaves an empty `user_email` empty, keeps the stored member settings when the proxy's `/team/info` response has no `team_memberships` or no `litellm_budget_table` for a member, and gives up after 60 seconds on a proxy that never answers, so those cases no longer plan the same change on every run or hang the plan
- **model**: The first `terraform apply -refresh=false` after upgrading from a version without `access_groups` no longer updates every `litellm_model` that omits it. That update reset values changed outside Terraform, such as `tpm` and token prices, and replaced resources that use `replace_triggered_by` on a model. The provider now reads the groups of such a model from the proxy once when it loads the old state, so a key or team that uses the model's `access_groups` gets the real groups instead of an empty list that allows every model, and `access_groups = []` removes groups that were added outside Terraform. When that read fails, the run stops with an error naming the model instead of planning the groups as unknown, because a saved plan applied after the proxy came back skipped the planned update and created the key or team with an empty list. A model the proxy no longer has is still planned as unknown
- **model**: A failed read of a model's access groups on the first run after the upgrade only stops the run when Terraform plans that model. A `removed` block that forgets the model and a `terraform import` of another resource never plan it, so they complete again as they did before the read was added
- **team_member, team_member_add**: An omitted `max_budget_in_team` is no longer sent as `0`, which gave the member a $0 budget and failed every request with `Budget has been exceeded`. The provider now reads the raw configuration, so an omitted budget is left out of `/team/member_add` and `/team/member_update`, an explicit `0` is still sent, and removing the argument sends `null` to clear the member budget. Both resources gain a computed `max_budget_in_team_configured` attribute so that switching between omitted and `0` shows up as a change. Members created by an earlier provider version keep their $0 budget until `max_budget_in_team` is set or the member is recreated, because Terraform sees no change to apply

### Added

- Configure write-only named authentication accounts (`additional_auth_wo` and `additional_auth_wo_version`) on `litellm_mcp_server`, read admin-visible `auth_profiles` metadata back on `litellm_mcp_server` and the `litellm_mcp_server` and `litellm_mcp_servers` data sources, configure `mcp_servers` and create-time `mcp_auth_profiles` grants under `object_permission` on `litellm_key`, and read `mcp_servers` and `mcp_auth_profiles` from the `litellm_key` and `litellm_keys` data sources.
- Configure `codex_priority` on `litellm_model` (preserving explicit `0` and omitting unset priorities), export `codex_priority` from the `litellm_model` and `litellm_models` data sources, and accept `none`, `minimal`, `xhigh`, `max`, and `default` for `reasoning_effort` on `litellm_model`.
- Configure `max_budget_in_organization` on `litellm_organization_member` and `litellm_organization_member_add` (preserving explicit `0` and omitting unset budgets and empty `user_email`).
- Configure `model_tpm_limit` and `model_rpm_limit` on `litellm_budget` and read them through the `litellm_budget` and `litellm_budgets` data sources, and clear `model_max_budget`, `model_tpm_limit`, and `model_rpm_limit` on `/budget/update` when removed from configuration.
- Configure MCP client metadata forwarding and OAuth identity binding on servers. Read both settings through the MCP server data sources, and configure MCP tool-search ranking and embedding models on keys and teams.
- Bind agents to an Okta or Microsoft Entra identity and read the binding through the agent data sources.
- Attach an existing budget to an organization, configure its per-model budgets, and set `max_budget_alert_emails` for spend threshold alerts on `litellm_organization` and its data source.
- Clear `max_parallel_requests` on `litellm_user` updates when the attribute is removed from configuration.
- Set shared batch enqueued-token pools on model deployments and per-model allocations on teams and projects.
- Override Lens collection on keys or inherit the team default.
- Configure per-key IP allowlists (`allowed_ips`) on `litellm_key` and read them through the `litellm_key` and `litellm_keys` data sources.
- **mcp_server**: Support `extra_headers` and `allow_all_keys` on `litellm_mcp_server`. Both attributes are read back from the proxy for drift tracking and preserve stored proxy values when omitted across updates and provider upgrades. Set `extra_headers = []` to clear forwarded headers and `allow_all_keys = false` to disable global virtual-key access.
- **model**: Optional `access_groups` set on `litellm_model`, sent as `model_info.access_groups` on create and applied through `PATCH /model/{id}/update` on change. Omitted keeps groups assigned elsewhere (for example by `litellm_access_group`) untouched with no diff; `[]` clears them.
- **mcp_server**: Support `allowed_tools` and AWS SigV4 credential attributes (`aws_region_name`, `aws_service_name`, `aws_role_name`, `aws_session_name`, `aws_access_key_id`, `aws_secret_access_key_wo`, and `aws_session_token_wo`, with `_wo_version` companions) on `litellm_mcp_server`. `allowed_tools` is read back from the proxy for drift tracking and clears when set to `[]`. Unchanged or omitted AWS credential fields and `allowed_tools` are omitted from `PUT /v1/mcp/server` so partial updates and provider upgrades preserve existing proxy state.
- **jwt_key_mapping**: Optional `jwt_issuer` argument on `litellm_jwt_key_mapping`, which scopes a mapping to one issuer from `litellm_jwtauth.issuers` so the same claim value from another trusted issuer no longer resolves to its virtual key. It is sent on `/jwt/key/mapping/new` and `/jwt/key/mapping/update` and read back from `/jwt/key/mapping/info`, so an issuer changed outside Terraform shows up as drift. Changing or removing it is an in-place update. Unset keeps today's global mapping
- **mcp_server**: Configure OAuth endpoints, flow selection, scopes, token exchange and ID-JAG settings from Terraform. Private keys and resource client secrets are write-only. Terraform tracks drift for configured fields that the proxy returns and preserves existing settings when they are omitted.

- **credential, model, mcp_server**: Write-only secret attributes so secrets never land in Terraform state (Terraform 1.11 or later). `litellm_credential` gains `credential_values_wo` (a JSON object, `jsonencode({...})`, since the SDK cannot mark a map write-only) with `credential_values_wo_version`, and `credential_values` becomes optional with exactly one of the two required. `litellm_model` gains `model_api_key_wo`, `aws_secret_access_key_wo` and `vertex_credentials_wo`, each with a `_wo_version` companion and each conflicting with its in-state twin. `litellm_mcp_server` gains `client_id`, `client_secret_wo` and `auth_value_wo` (with `_wo_version` companions), sent to the proxy as `credentials`, and `auth_type` now accepts every value the proxy does (`oauth2`, `api_key`, `bearer_token`, ...). Every `_wo` value is sent on each apply from the configuration and produces no diff, so bump its `_wo_version` to push a rotated secret. `litellm_vector_store.litellm_params` warns at plan time when it carries a secret-looking key such as `api_key`
- **team**: Optional `team_member_model_max_budget` argument on `litellm_team`, a JSON string of per-model budgets applied to every team member and sent as `team_member_model_max_budget` on `/team/new` and `/team/update`; read back from `team_member_budget_table.model_max_budget` on `/team/info` so out-of-band changes show as drift, with `budget_limit`/`time_period` treated as equal to the `max_budget`/`budget_duration` spelling the proxy stores; removing it sends `{}`, which clears every per-model member budget; `tpm_limit`/`rpm_limit` are rejected at plan time because the proxy rejects them on team budgets. Needs a proxy that includes [#43887](https://github.com/BerriAI/litellm/pull/43887): v1.105.0 and v1.106.0-rc.1 accept the field but silently drop it, so every plan shows a diff
- **model**: Optional `display_name` argument on `litellm_model`, sent as `model_info.display_name` and returned as `display_name` by `/v1/models`, so client model pickers show a readable name; changes are also persisted through `/model/{id}/update`, since proxies older than this provider drop the `model_info` sent to `/model/update`; also exported by the `litellm_model` and `litellm_models` data sources
- **key**: Computed `server_metadata` attribute on `litellm_key` exposing every metadata entry the proxy stores, so metadata created outside Terraform is visible in state and drift on it shows on refresh, while `metadata` keeps tracking only the declared entries and updates keep preserving undeclared ones
- **team_member_add**: `tpm_limit`, `rpm_limit`, `budget_duration`, and `allowed_models` attributes on `litellm_team_member_add`, applied to every member of the resource; `budget_duration` and `allowed_models` ride on `/team/member_add`, while the limits are sent through `/team/member_update`, which is where the proxy accepts them
- **team**: Optional `team_id` argument on `litellm_team`, so teams can be created with a stable, human-readable ID instead of a provider-generated UUID; changing it forces replacement
- `litellm_jwt_key_mapping` accepts `token_id` as an alternative to `key`, so a
  mapping can name its virtual key by the SHA-256 hash the proxy stores instead
  of by the plaintext. Exactly one of the two is required. This is what lets a
  mapping reference a key managed in the same configuration
  (`token_id = litellm_key.foo.token_id`), which `key` cannot do, because
  `litellm_key` marks its generated key write-only and referencing it fails at
  plan time. `POST /jwt/key/mapping/new` and `/jwt/key/mapping/update` gained a
  matching `token` field, validated as 64 lowercase hex characters so a
  plaintext key sent by mistake is rejected instead of hashed twice
- **jwt_key_mapping**: New `litellm_jwt_key_mapping` resource for the proxy's JWT to virtual key mappings, so JWT clients identified by a claim (`client_id`, `azp`, `sub`) map to virtual keys and inherit their models, budgets and rate limits. Supports `description` and `is_active`, rotating the mapped key in place, and forces replacement when the claim name or value changes
- **team**: `soft_budget`, `tags`, and `soft_budget_alerting_emails` attributes on `litellm_team`, matching what `/team/new` and `/team/update` already accept; `soft_budget_alerting_emails` is sent under `metadata`, where the proxy reads it
- **user**: New `litellm_user` resource and `litellm_user` / `litellm_users` data sources for managing internal users
- **budget**: New `litellm_budget` resource and `litellm_budget` / `litellm_budgets` data sources for reusable budget objects
- **tag**: New `litellm_tag` resource and `litellm_tag` / `litellm_tags` data sources for spend and routing tags
- **project**: New `litellm_project` resource and `litellm_project` / `litellm_projects` data sources
- **guardrail**: New `litellm_guardrail` resource and `litellm_guardrail` / `litellm_guardrails` data sources; `litellm_params` is sensitive and never read back into state
- **prompt**: New `litellm_prompt` resource and `litellm_prompt` / `litellm_prompts` data sources for prompt templates
- **agent**: New `litellm_agent` resource and `litellm_agent` / `litellm_agents` data sources for A2A agents
- **search_tool**: New `litellm_search_tool` resource and `litellm_search_tool` / `litellm_search_tools` data sources
- **access groups**: New `litellm_access_group` and `litellm_unified_access_group` resources with matching singular and plural data sources
- **fallback**: New `litellm_fallback` resource and data source for per-model fallbacks (general, context window and content policy)
- **block resources**: New `litellm_key_block` and `litellm_team_block` resources to manage the blocked state of existing keys and teams
- **data sources for existing resources**: New `litellm_key` / `litellm_keys`, `litellm_team` / `litellm_teams`, `litellm_model` / `litellm_models`, `litellm_organization` / `litellm_organizations` and `litellm_mcp_server` / `litellm_mcp_servers` data sources
- **key**: New arguments `budget_id`, `enforced_params`, `allowed_routes`, `allowed_passthrough_routes`, `rpm_limit_type`, `tpm_limit_type`, `prompts`, `organization_id` and `project_id`
- **team**: New arguments `model_aliases`, `guardrails`, `prompts`, `team_member_budget`, `team_member_budget_duration`, `team_member_rpm_limit`, `team_member_tpm_limit`, `team_member_key_duration`, `model_rpm_limit`, `model_tpm_limit`, `allowed_passthrough_routes`, `rpm_limit_type` and `tpm_limit_type`
- **import**: `terraform import` support for `litellm_team`, `litellm_model`, `litellm_organization`, `litellm_mcp_server`, `litellm_vector_store` and every new resource

### Fixed

- **tag**: `litellm_tag` now reads `model_max_budget` back from `litellm_budget_table.model_max_budget` on `/tag/info`, so a per-model budget changed outside Terraform shows up as drift and `terraform import` fills it in. Equivalent JSON, such as another key order or `10.0` against `10`, produces no diff. A tag that leaves `model_max_budget` out keeps the proxy's value in state without a diff and never sends it back, so the limits of a budget linked through `budget_id` are left alone, and `"{}"` clears it. `budget_id` is now computed, so a tag created with inline budget fields no longer plans `budget_id -> null` on every run. Read also clears `budget_id` and the inline limits (`max_budget`, `soft_budget`, `max_parallel_requests`, `tpm_limit`, `rpm_limit`, `budget_duration`) in state when the proxy no longer holds them, so a limit removed outside Terraform is planned again instead of staying missing. A `model_max_budget` written with `budget_limit`, `time_period` or numeric strings compares equal to the form the proxy stores after an update, and adding the first budget field to a tag without a budget plans `budget_id` as known after apply. Fixes [#47010](https://github.com/BerriAI/litellm/issues/47010)
- `litellm_team_member` and `litellm_team_member_add` now read the team from `/team/info` on refresh. A member removed outside Terraform, or a deleted team, drops out of state so the next plan adds it back and destroy no longer fails. A changed role and a changed per-member budget setting that the configuration sets now show up as drift, and so does a changed email on `litellm_team_member`. A setting the configuration leaves out is not refreshed, and `litellm_team_member_add` only uses `user_id` and `user_email` to find its members. Members of one `litellm_team_member_add` whose settings differ from each other are reported through the new `member_settings_in_sync` attribute, and the next apply writes the configured settings to all of them. The key the provider uses must now be allowed to call `GET /team/info`, otherwise plan and apply fail with 403.
- **unified_access_group**: Removing `description` from a `litellm_unified_access_group`, or setting it to `""`, now clears it on the proxy. Before, the update left the field out, the proxy kept the old text, and every plan showed the same change again. A description cleared outside Terraform now shows up as drift. Destroying a group that is already gone on the proxy (a 404) now succeeds, for example with `terraform destroy -refresh=false`. A description typed in the Admin UI on a group whose config has no `description` is cleared by the next apply, where it used to survive. To keep it, copy it into the config or add `lifecycle { ignore_changes = [description] }`
- **team_member**: `litellm_team_member` create now sets `max_budget_in_team` when the user is already on the team, for example through `litellm_user.teams`. `/team/member_add` skips a user who is already a member, so the first apply left the budget unset. Create now follows it with `/team/member_update` when the add response shows no new membership, so a key limited to `/team/member_add` can still create new members with a budget. If that call fails, create saves nothing to state, so the next apply retries it instead of deleting and recreating the member, which would remove their team keys

- Destroying `litellm_team_member` or `litellm_team_member_add` now succeeds when the proxy returns 400 with `User not found in team`. This lets Terraform finish destroy after organization cleanup removes the membership. Other errors still fail destroy and keep the resource in state.
- **model**: Turning off `thinking_enabled`, clearing `reasoning_effort`, or removing an entry from `additional_litellm_params` now removes that value from the deployment. This covers keys `/model/update` does not declare as fields, such as `guardrails`, `request_timeout`, and `additional_drop_params`. Removing a declared one, such as `tags` or `timeout`, still keeps the stored value, as before. On a proxy that includes the fix for [#48407](https://github.com/BerriAI/litellm/issues/48407), `/model/update` keeps a stored value the request leaves out, so the provider now sends these keys as `null`, which that proxy treats as a removal. An older proxy treats `null` as keep, so against one these values stay on the deployment until the proxy is upgraded
- **model**: `additional_drop_params` in `litellm_model.additional_litellm_params` is now sent to the proxy as the deployment's `additional_drop_params` list, the same list a `model_list` entry takes. Before, the provider never sent the list and instead deleted every key it named from `litellm_params`, so a `store` or `vertex_location` listed there was lost and requests still carried the parameters (#38349). The value must be a JSON list of parameter names such as `jsonencode(["store"])`, which `terraform plan` now checks, and `null` entries are skipped as before. When the configuration sets the list, refresh reads the stored list back from the proxy, so a list changed outside Terraform shows up as drift. On a model an older provider created, the proxy has no stored list, so the first plan after upgrading shows the list and every listed key the configuration sets as changes, since that apply writes them. A write-only secret such as `model_api_key_wo` is never shown in a plan
- **user**: `litellm_user` updates no longer send `blocked`, which `/user/update` writes into the user table where no such column exists, so every update failed with a 400 (`Could not find field at upsertOneLiteLLM_UserTable.create.blocked`). Create still sends `blocked`, including `false`, so a `default_internal_user_params.blocked` on the proxy cannot block the auto-created key. Changing `blocked` after creation has no effect, since the proxy has no user-level block; use `litellm_key_block` instead
- **key**: `litellm_key` and `litellm_key_block` drop a key deleted outside Terraform from state again now that `/key/info` serves deleted keys with `status = "deleted"` instead of a 404, so plan recreates it, and destroying a `litellm_key` the proxy already deleted succeeds instead of failing on the 404 `No keys found` from `/key/delete`
- **model**: `litellm_model` refresh now reads the `{"data": [...]}` envelope `/model/info` returns, so `model_info` fields changed outside Terraform show up as drift instead of silently keeping the previous state
- **key**: An update that changes `team_id` and fails because the key was already cascade-deleted along with its previous team now recovers by recreating the key under the new team, instead of aborting the apply. The key's absence is confirmed against the proxy first, so an unrelated failure still errors out, and a `team_id` change between two teams that both still exist stays a plain in-place update
- **credential**: create now reports a `credential_name` collision as a clear error naming the `terraform import` command that adopts the existing credential, instead of surfacing the proxy's raw 500 with a Prisma `Unique constraint failed` message. New `adopt_existing` argument (default `false`) opts into taking the existing credential over during create, which makes `apply` idempotent again once state loses track of a credential that still exists on the proxy. Requires a proxy that answers 409 on the collision; older proxies are still detected by their 500 message
- **credential**: credential names and `model_id` are now percent-encoded in request URLs, so a name containing `/`, `?`, `#` or spaces reaches the proxy intact instead of being cut at the first reserved character and read, updated or deleted as a different credential
- **credential**: update now sends `model_id`, so a `model_id`-scoped credential keeps resolving its values from that deployment on update and on adoption instead of being overwritten with the literal `credential_values`; needs a proxy from 1.102.0, older proxies ignore the field
- **team**: Read now decodes the `team_info` envelope `/team/info` actually returns, so team attributes refresh from the proxy instead of always falling back to the prior state
- **key**: Read now unwraps the `info` envelope `/key/info` actually returns; previously reads mapped nothing back into state, so drift on a key was never detected
- **key**: Read now picks up `model_rpm_limit`, `model_tpm_limit`, `guardrails`, `tags`, `enforced_params`, `allowed_passthrough_routes`, `rpm_limit_type`, `tpm_limit_type` and `prompts` from `info.metadata`, where the proxy actually stores them; previously they stayed empty in state, so a matching config showed a permanent phantom diff on them and out-of-band changes to them were never detected
- **key**: Updates no longer send an empty `budget_duration`, which the proxy rejects with a 400; any update to a key without a configured `budget_duration` previously failed outright
- **key**: A config-supplied `key` value (write-only) is now forwarded to `/key/generate`; previously it was silently dropped and the proxy generated a random key instead
- **security**: The `litellm_key` data source and `litellm_key_block` resource normalize raw `sk-` keys to their SHA-256 token hash before building request URLs and resource IDs, so plaintext keys no longer land in reverse-proxy access logs, Terraform plan output, or state IDs
- **mcp_server, model, key, organization_member**: Requests now accept any 2xx response instead of requiring exactly HTTP 200; the proxy legitimately returns 201 from `POST /v1/mcp/server` (and other create endpoints), so `litellm_mcp_server` create previously succeeded on the proxy but failed in the provider, leaving the resource out of state and risking a duplicate server on retry
- **unified_access_group**: create now accepts any 2xx response instead of requiring exactly HTTP 200; `POST /v1/unified_access_group` legitimately returns 201, so creation previously succeeded on the proxy but failed in the provider, leaving the group out of state and forcing a `terraform import` to recover on the next apply's 409. Same fix and shape as the one already applied to `mcp_server`/`model`/`key`/`organization_member`; `handleResponse` (shared by several other resources) was the one status-check helper that fix didn't reach. The legacy `litellm_access_group` resource calls the unrelated `/access_group/new` endpoint, which already returns 200, so it was never affected
- **model**: `mode` on `litellm_model` now accepts `responses`, `realtime`, `image_edit`, `ocr`, `search`, `video_generation`, `evaluation`, `decisions` and `extraction`, matching the modes `model_prices_and_context_window.json` already assigns to shipped models (for example `responses` on `azure/codex-mini` `realtime` on `amazon.nova-2-sonic-v1:0` and `extraction` on `cloudflare/clairic`); previously the enum only allowed `completion`, `embedding`, `image_generation`, `chat`, `moderation`, `audio_transcription`, `audio_speech` and `rerank`, so setting a model's `mode` to any of the missing values failed at plan time with `expected mode to be one of [...]`. `guardrail` and `vector_store` are deliberately left out, since those are modeled as the dedicated `litellm_guardrail` and `litellm_vector_store` resources rather than as a `litellm_model` mode
- **mcp_server**: A plan right after a clean apply of a minimal litellm_mcp_server no longer shows changes. alias is now computed so the proxy's default (the server name) is kept, spec_version keeps the configured value when the proxy returns none, and an mcp_info block the proxy fills with fields the provider does not model is no longer written to state

### Changed

- **model** (breaking): on a proxy that includes [#46902](https://github.com/BerriAI/litellm/pull/46902), `litellm_model` updates now save the `model_info` the provider sends to `/model/update`, so `pricing_base_model`, `tier` and `mode` changes take effect. The first apply after upgrading the proxy overwrites values set outside Terraform with the configuration's, including `tier`, which defaults to `free`, and `base_model`, which falls back to the deployment name when `pricing_base_model` is unset. Run `terraform plan` before that apply and copy any value to keep into the configuration
- **model** (breaking): a key named in `additional_litellm_params.additional_drop_params` is no longer deleted from the deployment's `litellm_params`. A configuration that also sets that key, such as `vertex_location`, stores it on the deployment at its next apply, and the proxy applies the drop list to requests instead. For `vertex_location` this changes routing. `/v1/messages` calls now go to the configured region, while chat completions drop a listed `vertex_location` and use the default region. To keep such a key off a deployment, remove its attribute and replace the model with `terraform apply -replace`, which gives it a new model id, since an update keeps a stored value the provider leaves out. `model`, `custom_llm_provider` and `merge_reasoning_content_in_choices` are always sent. A value that is not a JSON list of names, such as a bare `"store"` or an empty string, now fails the plan, and with it `terraform destroy`, instead of being stored as a string the proxy ignores. Rewrite it as `jsonencode([...])`, or remove the model without fixing it through `terraform destroy -refresh=false`
- **key** (breaking): `model_max_budget` on `litellm_key` is now a JSON string of per-model budget objects (`jsonencode({"gpt-4o-mini" = {budget_limit = 50, time_period = "30d"}})`), matching `litellm_user`, `litellm_budget` and `litellm_tag`. The old `map(number)` form sent bare numbers to `/key/generate`, which the proxy rejects with a 500 (`'int' object is not iterable`), so every key with a non-empty `model_max_budget` failed to apply. Existing state upgrades automatically (schema version 1) and the attribute is refilled from the proxy on the next read; configurations still using the map form must be rewritten
- **Versioning**: the provider is now published at the LiteLLM version, from the same commit as the proxy, on every LiteLLM release (dev, rc, stable). The `0.x` line ends at `0.4.0`; a `~> 0.4` constraint will not receive further releases, so re-pin to the LiteLLM version your proxy runs (for example `~> 1.99.0`). Existing `0.x` versions remain in the registry and keep verifying

## [0.4.0] - 2026-08-06

### Fixed

- **organization**: Send `PATCH` instead of `POST` to `/organization/update` and `/organization/member_update`, matching the methods the LiteLLM proxy serves; organization and organization member updates previously failed with a 405
- **team_member**: Include `role` in the update payload so a role change on an existing `litellm_team_member` is applied instead of being silently dropped

### Changed

- The provider source of truth moved to `litellm/deploy/terraform/provider/` in [BerriAI/litellm](https://github.com/BerriAI/litellm); this repository is now a release mirror. CI in the monorepo statically audits every endpoint the provider calls against the proxy's OpenAPI schema on every change
- **mcp_server**, **vector_store**: `env` and `litellm_params` are now marked sensitive, so they are redacted from plan/apply output, and they are no longer read back from the API into state — the configured value is authoritative. If the proxy returns values that differ from the configuration, that drift is no longer surfaced on refresh
- Dependency updates: `grpc` and `golang.org/x` modules

## [0.3.0] - 2026-07-13

Released from the mirror repository before the source move was complete; this entry backfills it in the monorepo changelog.

### Added

- **model**: Add optional `pricing_base_model` attribute that sets `model_info.base_model` (the cost-map lookup key) independently of routing. Deployments whose routing name differs from the pricing key (for example Azure Data Zone, routed as `azure/gpt-4.1` but priced via `us/gpt-4.1-2025-04-14`) can now be billed correctly without breaking routing. When unset, behavior is unchanged and `base_model` continues to drive both routing and pricing (#47)

## [0.2.2] - 2026-05-13

### Fixed

- **key**: Include `tags` in `UpdateKey` payload so tag changes on an existing `litellm_key` are applied on update instead of being silently dropped (#41)

## [0.2.1] - 2026-04-13

### Fixed

- **team, organization**: Use pointer types for `tpm_limit`, `rpm_limit`, and `max_budget` to prevent zero-value diffs on every `terraform plan` when these fields are not configured (#31)

## [0.2.0] - 2026-04-03

### ⚠️ Breaking Changes

#### `litellm_key`: API keys are no longer stored in Terraform state

**Why this change?** Storing raw API keys in Terraform state is a security risk — state files are often stored in S3, Terraform Cloud, or other backends where the key could be exposed even with encryption at rest. This release eliminates that risk entirely.

**What changed:**
- The `key` attribute is now **write-only** — available during `terraform apply` so you can pipe it to a secrets manager, but never persisted to state
- The resource ID has changed from the raw key value to its **SHA-256 hash (`token_id`)** — safe to store in state, cannot be used to authenticate
- **Requires Terraform 1.11+**

**Migration steps for existing `litellm_key` resources:**

1. Find the `token_id` for each key via the LiteLLM UI or `GET /key/info?key=<your-key>`
2. Remove the old resource from state:
   ```
   terraform state rm litellm_key.example
   ```
3. Re-import using the token_id:
   ```
   terraform import litellm_key.example <token_id>
   ```

> ⚠️ After upgrading, you cannot retrieve the raw key from state. Make sure you have the key value stored somewhere safe before migrating, or plan to rotate the key after re-import.

**Security best practice:** Since the key is only available during the initial `terraform apply`, pipe it directly to a secrets manager:

```hcl
resource "aws_ssm_parameter" "litellm_key" {
  name  = "/myapp/litellm-key"
  type  = "SecureString"
  value = litellm_key.example.key
}
```

### Fixed

- **key**: API key is no longer stored in Terraform state. The `key` attribute is now write-only and `token_id` is used as the resource ID (#27)
- **model**: Handle eventual consistency in model reads post-create (#26)

## [0.1.2] - 2026-02-17

### Added
- **Documentation**: Added RELEASING.md with comprehensive release process documentation
  - GPG key setup instructions
  - Step-by-step release workflow
  - Troubleshooting guide
  - Security best practices

## [0.1.1] - 2026-02-11

### Added
- **New Model Modes**: Added support for `audio_speech` and `rerank` model modes
  - `audio_speech`: For text-to-speech models (e.g., Gemini TTS, OpenAI TTS)
  - `rerank`: For reranking/semantic ranking models (e.g., Cohere Rerank, Vertex AI Semantic Ranker)

### Fixed
- Implemented exponential backoff for credential reads
- Only include cost fields when explicitly set in model resource
- Added litellm_credential_name support

## [0.3.14] - 2025-08-24

### Added
- **Enhanced JSON Parsing**: Added support for JSON string parsing in `additional_litellm_params`
  - JSON objects and arrays (starting with `{` or `[`) are now automatically parsed
  - Maintains backward compatibility with existing string-to-type conversion
  - Enables complex nested parameter configurations
- **Parameter Dropping Feature**: Added `additional_drop_params` special parameter
  - Allows removal of unwanted parameters from final `litellm_params` before API submission
  - Specified as JSON array string: `"additional_drop_params" = "[\"reasoningEffort\"]"`
  - Useful for overriding or removing built-in parameters when needed
- **Enhanced Examples**: Updated `examples/model_additional_params.tf` with comprehensive JSON parsing examples
  - Demonstrates all supported value types (boolean, integer, float, string, JSON objects/arrays)
  - Includes real-world Azure model configuration with parameter dropping
  - Shows both simple and complex use cases

### Changed
- **Documentation Enhancement**: Updated `docs/resources/model.md` with detailed JSON parsing documentation
  - Added comprehensive explanation of conversion rules and behavior
  - Included special `additional_drop_params` parameter documentation
  - Enhanced examples showing all supported parameter types and JSON parsing capabilities

### Technical Details
- Enhanced parameter processing logic in `createOrUpdateModel()` function
- Added JSON detection and parsing for string values starting with `[` or `{`
- Implemented parameter filtering system for `additional_drop_params`
- Maintains full backward compatibility with existing configurations

## [0.3.13] - 2025-08-24

### Changed
- Documentation: Performed a documentation audit and improvements across resources and data-sources. Added missing argument references, clarified types/defaults, documented implementation behaviors (e.g., additional_litellm_params parsing and state-preservation), and added an `examples/` directory with runnable HCL examples (starting with `examples/model_additional_params.tf`).
- Docs: Updated `docs/resources/model.md` with missing fields (`vertex_*`, pixel/second cost fields, and `additional_litellm_params`) and added conversion rules and an example.
- Docs Index: Added references to the new `examples/` directory in `docs/index.md`.

## [0.3.12] - 2025-08-13

### Added
- **New AWS Parameters**: Added `aws_session_name` and `aws_role_name` to model resource for cross-account access scenarios
  - Support for AWS session names in cross-account access configurations
  - Support for AWS IAM role names for cross-account access
  - Enhanced AWS Bedrock integration capabilities

### Changed
- **Documentation Overhaul**: Comprehensive update to all provider documentation
  - Updated provider source references from `bitop/litellm` to `registry.terraform.io/ncecere/litellm`
  - Consolidated all scattered example files into organized documentation structure
  - Enhanced all resource documentation with multiple real-world examples
  - Added comprehensive cross-resource integration examples
- **Vector Store Documentation**: Updated to reflect only officially supported LiteLLM providers
  - Removed unsupported providers (Pinecone, Weaviate, Chroma, Qdrant, Milvus, FAISS)
  - Added accurate examples for supported providers: AWS Bedrock Knowledge Bases, OpenAI Vector Stores, Azure Vector Stores, Vertex AI RAG Engine, PG Vector
  - Updated provider-specific parameters with correct configurations
  - Added references to official LiteLLM documentation
- **Project Organization**: Cleaned up project structure
  - Removed scattered example files from root directory
  - Consolidated all examples into comprehensive documentation
  - Updated README.md to reflect current capabilities and structure

### Fixed
- Corrected vector store provider documentation to match LiteLLM's official capabilities
- Updated all documentation links and references for accuracy

## [0.3.11] - 2025-08-10

### Added
- **New Resource**: `litellm_credential` - Manage credentials for secure authentication
  - Support for storing sensitive credential values (API keys, tokens, etc.)
  - Non-sensitive credential information storage
  - Model ID association for credentials
  - Secure handling of sensitive data with Terraform's sensitive attribute
- **New Resource**: `litellm_vector_store` - Manage vector stores for embeddings and RAG
  - Support for multiple vector store providers (Pinecone, Weaviate, Chroma, Qdrant, etc.)
  - Integration with credential management for secure authentication
  - Configurable metadata and provider-specific parameters
  - Full CRUD operations for vector store lifecycle management
- **New Data Source**: `litellm_credential` - Retrieve information about existing credentials
  - Read-only access to credential metadata (sensitive values excluded for security)
  - Support for model ID filtering
  - Cross-stack and cross-configuration referencing capabilities
- **New Data Source**: `litellm_vector_store` - Retrieve information about existing vector stores
  - Complete vector store information retrieval
  - Support for monitoring, validation, and cross-referencing use cases
  - Metadata-based conditional logic support
- Enhanced API response handling for credential and vector store operations
- Comprehensive documentation and examples for new resources and data sources
- Example Terraform configurations for common use cases

### Changed
- Extended `utils.go` with specialized API response handlers for credentials and vector stores
- Updated provider configuration to include new resources and data sources
- Enhanced error handling for credential and vector store not found scenarios

## [0.3.10] - 2025-08-10

### Added
- **New Resource**: `litellm_mcp_server` - Manage MCP (Model Context Protocol) servers
  - Support for HTTP, SSE, and stdio transport types
  - Configurable authentication types (none, bearer, basic)
  - MCP access groups for permission management
  - Cost tracking configuration for MCP tools
  - Environment variables and command arguments for stdio transport
  - Health check status monitoring
  - Comprehensive documentation and examples

### Changed
- Updated provider to support MCP server management functionality
- Enhanced API response handling for MCP-specific operations

## [0.3.9] - 2025-08-10

### Fixed
- Fixed issue where omitting `budget_duration` in key resource caused API error "Invalid duration format"
- Added missing `omitempty` JSON tag to `BudgetDuration` field in Key struct to prevent sending empty strings to API

## [0.3.8] - 2025-08-08

### Added
- Added `additional_litellm_params` field to model resource for custom parameters beyond standard ones
- Support for passing custom parameters like `drop_params`, `timeout`, `max_retries`, `organization`, etc.
- Automatic type conversion for string values to appropriate types (boolean, integer, float)
- Full backward compatibility with existing model configurations
- Comprehensive example demonstrating various use cases with different providers

## [0.3.7] - 2025-08-08

### Fixed
- Fixed issue where changing max_budget_in_team didn't update existing team members with new budget
- Added budget change detection using d.HasChange to update ALL existing members when budget changes
- Implemented tracking to avoid duplicate API calls for members already updated
- Enhanced debug logging for budget update operations

## [0.3.6] - 2025-08-08

### Fixed
- Fixed issue where models deleted from LiteLLM proxy caused terraform plan to fail instead of planning recreation
- Enhanced ErrorResponse struct to properly parse LiteLLM proxy error format with Detail field
- Improved isModelNotFoundError function to detect "not found on litellm proxy" messages in Detail.Error field

## [0.3.5] - 2025-08-08

### Fixed
- Fixed team member update behavior to use member_update endpoint instead of delete/re-add
- Restored team_member_permissions functionality to litellm_team resource
- Enhanced team resource with proper permissions management endpoints

## [0.3.0] - 2025-04-23

### Fixed
- Implemented retry mechanism with exponential backoff for model read operations
- Added detailed logging for retry attempts
- Improved error handling for "model not found" errors

## [0.2.9] - 2025-04-23

### Fixed
- Increased delay after model creation from 2 to 5 seconds to fix "model not found" errors
- Added logging to confirm delay is working properly

## [0.2.8] - 2025-04-23

### Fixed
- Added delay after model creation to fix "model not found" errors when the LiteLLM proxy hasn't fully registered the model yet

## [0.2.7] - 2025-04-23

### Fixed
- Fixed issue where `thinking_enabled` and `merge_reasoning_content_in_choices` values were not being preserved in state, causing Terraform to want to modify them on every run

## [0.2.6] - 2025-03-13

### Added
- Added new `merge_reasoning_content_in_choices` option to model resource

## [0.2.5] - 2025-03-13

### Fixed
- Fixed issue where `thinking_budget_tokens` was being added to models that don't have `thinking_enabled = true`

## [0.2.4] - 2025-03-13

### Added
- Added new `thinking` capability to model resource with configurable parameters:
  - `thinking_enabled` - Boolean to enable/disable thinking capability (default: false)
  - `thinking_budget_tokens` - Integer to set token budget for thinking (default: 1024)

## [0.2.2] - 2025-02-06

### Added
- Added new `reasoning_effort` parameter to model resource with values: "low", "medium", "high"
- Added "chat" mode to model resource

### Changed
- Updated model mode options to: "completion", "embedding", "image_generation", "chat", "moderation", "audio_transcription"

## [1.0.0] - 2024-01-17

### Added
- Initial release of the LiteLLM Terraform Provider
- Support for managing LiteLLM models
- Support for managing teams and team members
- Comprehensive documentation for all resources
