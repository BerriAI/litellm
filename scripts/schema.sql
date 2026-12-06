-- 唯一 DDL（SSOT）。应用：psql -1 -v ON_ERROR_STOP=1 -v schema_sha256=<本文件字节的 sha256> -f scripts/schema.sql
CREATE TABLE schema_meta (
  id smallint PRIMARY KEY CHECK (id = 1),
  schema_sha256 text NOT NULL CHECK (schema_sha256 ~ '^[0-9a-f]{64}$'),
  applied_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE organizations (
  id uuid PRIMARY KEY, name text NOT NULL, limit_policy jsonb,
  allowed_models text[] NOT NULL DEFAULT '{}', is_system boolean NOT NULL DEFAULT false,
  end_user_auto_create boolean NOT NULL DEFAULT true, end_user_cap integer NOT NULL DEFAULT 100000 CHECK (end_user_cap >= 0),
  end_user_default_policy jsonb,
  blocked_end_users text[] NOT NULL DEFAULT '{}',   -- P8：这些外部 end_user id 在准入时按 blocked 处理（设计 §8.20.11 blocked_user_list）
  allowed_cidrs cidr[], auth_policy jsonb NOT NULL DEFAULT '{}',   -- P6：allowed_cidrs 为 NULL = 未配置该层
  logging_policy jsonb,   -- P8：NULL = 不覆盖上层的日志策略（§8.19.8）
  public_skills_index boolean NOT NULL DEFAULT false, skill_search_embedding_model text,   -- P9（§8.23.4、§8.23.7）
  search_tool_deny_by_default boolean NOT NULL DEFAULT false,   -- P9 Task 32：true = key、project、team、user 每层都必须显式列出 search tool（§8.23.9）
  request_log_retention_days integer CHECK (request_log_retention_days >= 0),   -- P9：NULL 取平台默认，0 为不保留
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX organizations_name_live ON organizations (name) WHERE deleted_at IS NULL;
-- P10（§8.11.2 `limit-policy-templates`，D19）：命名的限额策略；owner_org 为空是全局模板（任何组织的实体可引用），
-- 组织模板只能被本组织的实体引用（由用例保证）。teams、end_users、api_keys 的 limit_template_id 与内联 limit_policy 互斥。
CREATE TABLE limit_policy_templates (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 128),
  policy jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX limit_policy_templates_owner_name_live ON limit_policy_templates (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE teams (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), name text NOT NULL, limit_policy jsonb,
  limit_template_id uuid REFERENCES limit_policy_templates (id),   -- P10：与 limit_policy 互斥
  CONSTRAINT teams_limit_source_exclusive CHECK (limit_template_id IS NULL OR limit_policy IS NULL),
  allowed_models text[] NOT NULL DEFAULT '{}', model_aliases jsonb NOT NULL DEFAULT '{}', blocked boolean NOT NULL DEFAULT false,
  allowed_tags text[] NOT NULL DEFAULT '{}', default_tags text[] NOT NULL DEFAULT '{}',
  end_user_sources text[] NOT NULL DEFAULT '{header,body_user}', priority_class text, is_system boolean NOT NULL DEFAULT false,
  ptu_share numeric CHECK (ptu_share > 0 AND ptu_share <= 1),
  joinable boolean NOT NULL DEFAULT false,   -- P10：true = 成员可自助加入（设计 §8.11.2 `?joinable=true`、`join`）
  store_policy jsonb,   -- P4：NULL 等于 honor 加 30 天（§8.15）
  logging_policy jsonb,   -- P8（§8.19.8）
  allow_request_modification boolean NOT NULL DEFAULT false,   -- P8 H-T39-2：false = 请求体不得带 guardrails 等字段（fail closed）
  disable_global_guardrails boolean NOT NULL DEFAULT false, opted_out_global_guardrails uuid[] NOT NULL DEFAULT '{}',   -- P8 H-T39-2：默认不退出任何全局 guardrail
  managed_by_provider_id uuid, scim_detached_at timestamptz,   -- P6；外键在身份块（identity_providers 晚于本表创建）
  policies text[] NOT NULL DEFAULT '{}', allowed_prompts text[] NOT NULL DEFAULT '{}', allowed_plugins text[] NOT NULL DEFAULT '{}',   -- P9：allowed_prompts 空 = 不得引用任何 prompt（fail closed），allowed_plugins 空 = 不受限
  allowed_search_tools text[] NOT NULL DEFAULT '{}', allowed_harnesses text[] NOT NULL DEFAULT '{}',
  allowed_agents uuid[],   -- P9 Task 30：NULL = 不限制，空数组 = 一个也不可达；与 key 的 allowed_agents 取交集（§8.23.7）
  body_retention_days integer CHECK (body_retention_days >= 0),   -- P9：NULL 取平台默认，0 为不保留
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  UNIQUE (id, org_id) -- 复合外键目标（PF10）：账本行的 team 必须属于其 org
);
CREATE UNIQUE INDEX teams_org_name_live ON teams (org_id, name) WHERE deleted_at IS NULL;

-- 租户与身份（§6.1、§9；P2 Task 13）
CREATE TABLE users (
  id uuid PRIMARY KEY, email text NOT NULL,
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','disabled','scim_deactivated')),
  platform_role text CHECK (platform_role IN ('platform_admin','platform_viewer','billing_admin')),
  home_org_id uuid REFERENCES organizations (id), session_epoch bigint NOT NULL DEFAULT 0,
  password_hash text, password_changed_at timestamptz, managed_by_provider_id uuid,   -- P6；外键在身份块
  platform_role_granted_by_provider_id uuid,   -- P6；外键在身份块；仅 IdP 角色同步授予的平台角色有值
  display_name text CHECK (display_name IS NULL OR char_length(display_name) BETWEEN 1 AND 128),   -- P6 Task 24；SSO webhook 返回的显示名
  policies text[] NOT NULL DEFAULT '{}', allowed_prompts text[] NOT NULL DEFAULT '{}', allowed_plugins text[] NOT NULL DEFAULT '{}',   -- P9：allowed_prompts 空 = 不得引用任何 prompt（fail closed），allowed_plugins 空 = 不受限
  allowed_search_tools text[] NOT NULL DEFAULT '{}', allowed_harnesses text[] NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK (platform_role_granted_by_provider_id IS NULL OR platform_role IS NOT NULL)
);
CREATE UNIQUE INDEX users_email_live ON users (lower(email)) WHERE deleted_at IS NULL;
CREATE TABLE projects (
  id uuid PRIMARY KEY, org_id uuid NOT NULL, team_id uuid NOT NULL, name text NOT NULL, limit_policy jsonb,
  allowed_models text[] NOT NULL DEFAULT '{}', priority_class text,
  policies text[] NOT NULL DEFAULT '{}', allowed_prompts text[] NOT NULL DEFAULT '{}', allowed_plugins text[] NOT NULL DEFAULT '{}',   -- P9：allowed_prompts 空 = 不得引用任何 prompt（fail closed），allowed_plugins 空 = 不受限
  allowed_search_tools text[] NOT NULL DEFAULT '{}', allowed_harnesses text[] NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id), UNIQUE (id, team_id)
);
CREATE TABLE memberships (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), org_id uuid NOT NULL REFERENCES organizations (id),
  team_id uuid, role text NOT NULL CHECK (role IN ('org_admin','team_admin','project_admin','member','viewer')),
  project_id uuid, limit_policy jsonb, granted_by_provider_id uuid,   -- P6；外键在身份块
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  FOREIGN KEY (project_id, team_id) REFERENCES projects (id, team_id),
  CHECK ((role = 'org_admin') = (team_id IS NULL)), CHECK ((role = 'project_admin') = (project_id IS NOT NULL)),
  UNIQUE NULLS NOT DISTINCT (user_id, org_id, team_id, project_id)
);
CREATE TABLE service_accounts (
  id uuid PRIMARY KEY, org_id uuid NOT NULL, team_id uuid NOT NULL, name text NOT NULL,
  role text NOT NULL CHECK (role IN ('team_admin','project_admin','member','viewer')),
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','disabled')), created_by_user_id uuid NOT NULL REFERENCES users (id),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id)
);
CREATE TABLE tags (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), name text NOT NULL, limit_policy jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX tags_org_name_live ON tags (org_id, name) WHERE deleted_at IS NULL;
CREATE TABLE end_users (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), external_id text NOT NULL CHECK (length(external_id) BETWEEN 1 AND 512),
  limit_policy jsonb, blocked boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(),
  limit_template_id uuid REFERENCES limit_policy_templates (id),   -- P10：与 limit_policy 互斥
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CONSTRAINT end_users_limit_source_exclusive CHECK (limit_template_id IS NULL OR limit_policy IS NULL),
  UNIQUE (org_id, external_id)
);
-- EndUser 名额计数（D15）：行由 organizations 插入触发器创建
CREATE TABLE org_end_user_quota (org_id uuid PRIMARY KEY REFERENCES organizations (id), used integer NOT NULL DEFAULT 0 CHECK (used >= 0));

CREATE TABLE config_revision (
  org_id uuid REFERENCES organizations (id),
  revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX config_revision_scope ON config_revision (org_id) NULLS NOT DISTINCT;
INSERT INTO config_revision (org_id) VALUES (NULL);
-- 每个组织在插入时自动获得 revision 行（PF12）与 EndUser 名额行（D15）；P2 建组织无需另写
CREATE FUNCTION litellm_org_revision_row() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO config_revision (org_id) VALUES (NEW.id) ON CONFLICT DO NOTHING;
  INSERT INTO org_end_user_quota (org_id) VALUES (NEW.id) ON CONFLICT DO NOTHING;
  RETURN NEW;
END
$$;
CREATE TRIGGER organizations_config_revision AFTER INSERT ON organizations
  FOR EACH ROW EXECUTE FUNCTION litellm_org_revision_row();
CREATE TABLE api_keys (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid NOT NULL REFERENCES teams (id),
  state text NOT NULL CHECK (state IN ('pending_claim','active','rotating','blocked','expired','revoked')),
  block_reasons text[] NOT NULL DEFAULT '{}' CHECK (block_reasons <@ ARRAY['admin','owner_disabled']::text[]),
  -- 签发、归属与轮换列（P1 D35，P2 D18、D27）
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id), project_id uuid,
  name text, key_hash bytea UNIQUE CHECK (octet_length(key_hash) = 32), key_prefix text CHECK (key_prefix ~ '^[0-9A-Za-z]{8}$'), issued_at timestamptz,
  scopes text[] NOT NULL DEFAULT '{inference}', allowed_models text[] NOT NULL DEFAULT '{}', allowed_tags text[] NOT NULL DEFAULT '{}',
  default_tags text[] NOT NULL DEFAULT '{}', end_user_sources text[], limit_policy jsonb, priority_class text, bound_role text,
  limit_template_id uuid REFERENCES limit_policy_templates (id),   -- P10：只在谱系根行；与 limit_policy 互斥
  kind text NOT NULL DEFAULT 'standard' CHECK (kind IN ('standard','sandbox_session','oauth_session')),
  origin text NOT NULL DEFAULT 'manual' CHECK (origin IN ('manual','cli_login','jwt_mapping','playground')),
  expires_at timestamptz, predecessor_key_id uuid REFERENCES api_keys (id), claim_expires_at timestamptz, grace_until timestamptz,
  -- 轮换谱系根（P2 终审 E-FR-1 ②）：首个 key 为自身 id，successor 继承前任的根；key 级预算账户与限流作用域按根归属
  lineage_root_id uuid NOT NULL,
  -- key 限额是谱系属性（P2 终审复审 E-FR-2）：limit_policy 只在根行；limit_version 为根行的限额版本，
  -- 只由限额写入递增，与状态变更递增的 version 分离
  limit_version bigint NOT NULL DEFAULT 1 CHECK (limit_version >= 1),
  rotation_interval_s bigint CHECK (rotation_interval_s > 0), next_rotation_at timestamptz, deleted_at timestamptz,
  allowed_cidrs cidr[], allowed_routes text[],   -- P6 D44
  allowed_cache_controls text[],   -- cache_control_check（A.3.3）：key 可在请求里设置的缓存控制项（no-cache、no-store、ttl、s-maxage）；NULL = 不限，空数组 = 一个都不许（fail closed）
  allowed_passthrough_routes text[], denied_passthrough_routes text[],   -- P4 passthrough_route_acl（Task 24）
  logging_policy jsonb,   -- P8（§8.19.8）
  disable_global_guardrails boolean NOT NULL DEFAULT false,   -- P8 H-T39-2
  policies text[] NOT NULL DEFAULT '{}', allowed_prompts text[] NOT NULL DEFAULT '{}', allowed_plugins text[] NOT NULL DEFAULT '{}',   -- P9：allowed_prompts 空 = 不得引用任何 prompt（fail closed），allowed_plugins 空 = 不受限
  allowed_search_tools text[] NOT NULL DEFAULT '{}', allowed_harnesses text[] NOT NULL DEFAULT '{}',
  agent_id uuid,   -- P9：agent key（actor agent，§8.23.7）；外键在 agents 之后补加
  allowed_agents uuid[],   -- P9 Task 30：NULL = 不限制，空数组 = 一个也不可达；与 team 的 allowed_agents 取交集（§8.23.7）
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK ((state = 'blocked') = (cardinality(block_reasons) > 0)),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  -- 轮换谱系不跨租户：前任必须属于同一 team 与 org。同一归属（owner）由 Task 16 用例层保证：
  -- 两个 owner 列均可空（二选一），MATCH SIMPLE 复合外键遇 NULL 不检查，无法在 DDL 中约束
  UNIQUE (id, team_id, org_id),
  FOREIGN KEY (predecessor_key_id, team_id, org_id) REFERENCES api_keys (id, team_id, org_id),
  FOREIGN KEY (lineage_root_id, team_id, org_id) REFERENCES api_keys (id, team_id, org_id),
  CHECK ((predecessor_key_id IS NULL) = (lineage_root_id = id)),
  CHECK (lineage_root_id = id OR limit_policy IS NULL),
  CONSTRAINT api_keys_limit_source_exclusive CHECK (limit_template_id IS NULL OR (limit_policy IS NULL AND lineage_root_id = id)),
  -- key 所属 project 必须在该 key 的 team 内（Task 13 M2）
  FOREIGN KEY (project_id, team_id) REFERENCES projects (id, team_id),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1),
  CHECK ((issued_at IS NULL) = (key_hash IS NULL) AND (key_hash IS NULL) = (key_prefix IS NULL)),
  CHECK (issued_at IS NOT NULL OR state IN ('pending_claim','expired','revoked')),
  CHECK (state <> 'pending_claim' OR (predecessor_key_id IS NOT NULL AND claim_expires_at IS NOT NULL AND issued_at IS NULL)),
  CHECK (state <> 'rotating' OR grace_until IS NOT NULL),
  CHECK ((owner_service_account_id IS NULL) = (bound_role IS NULL))
);
CREATE UNIQUE INDEX api_keys_one_pending_per_predecessor ON api_keys (predecessor_key_id) WHERE state = 'pending_claim';
CREATE INDEX api_keys_team ON api_keys (team_id) WHERE deleted_at IS NULL;
CREATE INDEX api_keys_lineage ON api_keys (lineage_root_id);
-- key 生命周期任务的到期扫描（Task 22，D27）：每个到期时刻列一个部分索引，谓词与 domain `lifecycle_due` 的状态一致
CREATE INDEX api_keys_expiry_due ON api_keys (expires_at) WHERE state IN ('active','blocked') AND deleted_at IS NULL;
CREATE INDEX api_keys_grace_due ON api_keys (grace_until) WHERE state = 'rotating' AND deleted_at IS NULL;
CREATE INDEX api_keys_claim_due ON api_keys (claim_expires_at) WHERE state = 'pending_claim' AND deleted_at IS NULL;
CREATE INDEX api_keys_rotation_due ON api_keys (next_rotation_at) WHERE state = 'active' AND deleted_at IS NULL;
CREATE TABLE credentials (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), owner_user_id uuid REFERENCES users (id), name text NOT NULL,
  credential_kind text NOT NULL CHECK (credential_kind IN ('api_key','aws','gcp_service_account','azure_client_secret',
    'azure_api_key','oauth_device','oauth_client_credentials','ibm_iam','oci_api_key','gdch_service_account',
    'workload_identity','integration_secret','tls_client','databricks_oauth','identity_secret','saml_sp_keypair','oauth_private_key')),
  allowed_provider text, allowed_origins text[] NOT NULL DEFAULT '{}',
  ciphertext bytea NOT NULL, wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  -- P10 Task 14：个人 OAuth 连接（§8.11.1 me/provider-connections）：每个用户各自走一遍 device flow，令牌存 user_provider_connections
  -- [用户裁定 2026-12-04：ruling 28] chatgpt 与 github_copilot 只走个人连接，调用只用调用者本人的令牌，不回退到他人或平台令牌
  per_user_oauth boolean NOT NULL DEFAULT false,
  CHECK (owner_user_id IS NULL OR owner_org IS NOT NULL),
  CHECK (NOT per_user_oauth OR (credential_kind = 'oauth_device' AND owner_user_id IS NULL AND allowed_provider IN ('github_copilot', 'chatgpt'))),
  -- [用户裁定 2026-12-05：ruling 47] 部署级 oauth_device（平台保存 refresh token 并定时刷新）已移除，oauth_device 只作个人连接的模板
  CHECK (credential_kind <> 'oauth_device' OR per_user_oauth),
  CHECK (credential_kind <> 'workload_identity' OR owner_org IS NULL),
  -- [实现期回写 2026-12-06：组织私有凭证 crypto-shred]（§6.1、§8.16）：组织删除后由 dek_crypto_shred 任务清空密文与包裹的 DEK 并置 shredded_at，
  -- 行保留（已软删除的 deployment 等仍以外键引用）；shred 后的行不参与 KEK rewrap 与在用 KEK 统计
  shredded_at timestamptz,
  CHECK (shredded_at IS NULL OR (owner_org IS NOT NULL AND octet_length(ciphertext) = 0 AND octet_length(wrapped_dek) = 0))
);
CREATE UNIQUE INDEX credentials_owner_name ON credentials (owner_org, name) NULLS NOT DISTINCT;
CREATE INDEX credentials_kek ON credentials (kek_id);
-- P9 agent registry（§8.23.7）：grants、access_group_members 与 api_keys.agent_id 引用它，故位于其前
CREATE TABLE agents (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  card jsonb NOT NULL, card_version text NOT NULL CHECK (card_version IN ('0.3','1.0')),
  backend_kind text NOT NULL CHECK (backend_kind <> ''), backend_url text, credential_id uuid REFERENCES credentials (id),
  passthrough_headers text[] NOT NULL DEFAULT '{}',   -- static_headers and the kill switch are sealed together in secrets (§8.23.7)
  secrets bytea, secrets_team uuid REFERENCES teams (id),
  enabled boolean NOT NULL DEFAULT true, execution_mode text NOT NULL DEFAULT 'autonomous' CHECK (execution_mode IN ('autonomous','delegated')),
  price jsonb, require_trace_id boolean NOT NULL DEFAULT false, guardrails text[] NOT NULL DEFAULT '{}', limit_policy jsonb,
  bridge_config jsonb,   -- the platform parameters of a bridged agent, typed per backend_kind (§8.23.7); NULL for a2a
  CHECK (backend_kind <> 'a2a' OR bridge_config IS NULL),
  -- [用户裁定 2026-12-05：存储的 agent 定义，设计并实现]（§8.23.7.1）：backend_kind = 'model_group' 的行是存储的 agent 定义；
  -- model_group_id 的外键在 model_groups 之后补加；mcp_tools 只经 domain AgentMcpTool 读写，失效在调用时判定，不存外键
  model_group_id uuid, system_prompt text CHECK (octet_length(system_prompt) <= 65536),
  mcp_tools jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(mcp_tools) = 'array'),
  owner_team uuid REFERENCES teams (id), owner_user uuid REFERENCES users (id),
  CHECK (owner_team IS NULL OR owner_org IS NOT NULL), CHECK (owner_user IS NULL OR owner_team IS NOT NULL),
  CHECK ((backend_kind = 'model_group') = (model_group_id IS NOT NULL)),
  CHECK (backend_kind = 'model_group'
         OR (system_prompt IS NULL AND mcp_tools = '[]'::jsonb AND owner_team IS NULL AND owner_user IS NULL)),
  CHECK (backend_kind <> 'model_group'
         OR (backend_url IS NULL AND credential_id IS NULL AND bridge_config IS NULL AND secrets IS NULL
             AND price IS NULL AND limit_policy IS NULL AND guardrails = '{}' AND passthrough_headers = '{}')),
  visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('private','public')), public boolean NOT NULL DEFAULT false,
  identity_managed boolean NOT NULL DEFAULT false, created_by_user_id uuid REFERENCES users (id),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK (public = (visibility = 'public')), CHECK (visibility <> 'public' OR owner_org IS NULL),
  CHECK ((secrets IS NULL) = (secrets_team IS NULL))
);
CREATE UNIQUE INDEX agents_owner_name_live ON agents (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE agent_identities (
  agent_id uuid PRIMARY KEY REFERENCES agents (id) ON DELETE CASCADE, active boolean NOT NULL DEFAULT true,
  provider text NOT NULL, issuer text NOT NULL, tenant_id text NOT NULL, client_id text NOT NULL, service_principal_id text,
  required_roles text[] NOT NULL DEFAULT '{}', required_scopes text[] NOT NULL DEFAULT '{user_impersonation}',
  revision bigint NOT NULL DEFAULT 1 CHECK (revision >= 1), last_authenticated_at timestamptz,
  UNIQUE (provider, tenant_id, client_id), UNIQUE (issuer, service_principal_id)
);
CREATE TABLE retired_agent_identities (
  id uuid PRIMARY KEY, agent_id uuid REFERENCES agents (id) ON DELETE SET NULL,
  provider text NOT NULL, issuer text NOT NULL, tenant_id text NOT NULL, client_id text NOT NULL,
  UNIQUE (provider, tenant_id, client_id)
);
CREATE TABLE retired_agents (original_agent_id uuid PRIMARY KEY, retired_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE verified_subjects (
  id uuid PRIMARY KEY, issuer text NOT NULL, tenant_id text NOT NULL, oid text NOT NULL,
  kind text NOT NULL DEFAULT 'human' CHECK (kind <> ''), user_id uuid REFERENCES users (id) ON DELETE CASCADE,
  verified_via text NOT NULL DEFAULT 'sso_interactive', verified_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (issuer, tenant_id, oid)
);
CREATE INDEX verified_subjects_user ON verified_subjects (user_id);
ALTER TABLE api_keys ADD FOREIGN KEY (agent_id) REFERENCES agents (id);
CREATE TABLE subscription_accounts (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  provider text NOT NULL CHECK (provider <> ''), account_id text NOT NULL CHECK (account_id <> ''), label text,
  monthly_fee numeric NOT NULL CHECK (monthly_fee >= 0), currency text NOT NULL DEFAULT 'USD' CHECK (currency ~ '^[A-Z]{3}$'),
  billing_period_start date NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX subscription_accounts_owner_name_live ON subscription_accounts (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX subscription_accounts_owner_account_live ON subscription_accounts (owner_org, provider, account_id) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE router_profiles (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  kind text NOT NULL CHECK (kind IN ('semantic','complexity','adaptive','quality')), config jsonb NOT NULL,
  default_target text, tags text[] NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX router_profiles_owner_name_live ON router_profiles (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE model_groups (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL,
  aliases text[] NOT NULL DEFAULT '{}', admission jsonb NOT NULL DEFAULT '{}',   -- D14：domain GroupAdmission
  -- P3 D26、D27：通配 group（§8.4.2.2）；三个 jsonb 只经 domain RoutingPolicy、CachePolicy、WildcardPolicy 读写
  kind text NOT NULL DEFAULT 'exact' CHECK (kind IN ('exact','wildcard','smart_router')),
  router_profile_id uuid REFERENCES router_profiles (id),   -- P9（§8.24.1）
  routing_policy jsonb NOT NULL DEFAULT '{}', cache_policy jsonb NOT NULL DEFAULT '{}', wildcard jsonb,
  public boolean NOT NULL DEFAULT false, routing_preferences jsonb,   -- P9（§8.23.17、§8.24.5）
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK ((kind = 'wildcard') = (wildcard IS NOT NULL)),
  CHECK ((kind = 'smart_router') = (router_profile_id IS NOT NULL))
);
-- 软删除（R4）：名称只在未删除的行中唯一
CREATE UNIQUE INDEX model_groups_owner_name ON model_groups (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
ALTER TABLE agents ADD FOREIGN KEY (model_group_id) REFERENCES model_groups (id);   -- §8.23.7.1
CREATE TABLE deployments (
  id uuid PRIMARY KEY, model_group_id uuid NOT NULL REFERENCES model_groups (id), owner_org uuid REFERENCES organizations (id),
  provider text NOT NULL, endpoint jsonb NOT NULL, credential_id uuid REFERENCES credentials (id),
  admin_state text NOT NULL DEFAULT 'enabled' CHECK (admin_state IN ('enabled','disabled')),
  rpm bigint CHECK (rpm > 0), tpm bigint CHECK (tpm > 0), ptu_count integer CHECK (ptu_count > 0),
  cost_per_ptu_per_hour numeric CHECK (cost_per_ptu_per_hour >= 0),
  -- P3 D26、D27：endpoint 只经 domain Endpoint、params 只经 DeploymentParams 读写；通配 group 下 upstream_model 含 {capture}
  upstream_model text NOT NULL, protocol text, weight integer NOT NULL DEFAULT 1 CHECK (weight >= 0),
  region text, tags text[] NOT NULL DEFAULT '{}', params jsonb NOT NULL DEFAULT '{}',
  lar1_type text,   -- P9（§8.24.6）
  subscription_account_id uuid REFERENCES subscription_accounts (id),   -- P9（§8.23.20）
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
-- 模型发现结果（§8.4.2.4，P3 D26）：由选主任务写入，/v1/models 读取
CREATE TABLE discovered_models (
  deployment_id uuid NOT NULL REFERENCES deployments (id), model_id text NOT NULL,
  first_seen_at timestamptz NOT NULL DEFAULT now(), last_seen_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (deployment_id, model_id)
);
-- P9 sandbox profile、code interpreter 工具与 harness 会话（§8.23.6）；执行体与后端凭证只在 sandbox-runner
CREATE TABLE sandbox_profiles (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  parent_profile_id uuid REFERENCES sandbox_profiles (id), backend text NOT NULL CHECK (backend <> ''),
  image text CHECK (image ~ '^sha256:[0-9a-f]{64}$'), cpu numeric CHECK (cpu > 0), memory_mib bigint CHECK (memory_mib > 0),
  disk_mib bigint CHECK (disk_mib > 0), pids integer CHECK (pids > 0),
  max_session_seconds integer NOT NULL CHECK (max_session_seconds > 0), max_turn_seconds integer NOT NULL CHECK (max_turn_seconds > 0),
  egress_policy jsonb NOT NULL DEFAULT '{"mode":"deny_all_except_gateway"}', allowed_harnesses text[] NOT NULL DEFAULT '{}',
  price_per_second numeric NOT NULL CHECK (price_per_second >= 0), price_per_session numeric NOT NULL CHECK (price_per_session >= 0),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX sandbox_profiles_owner_name_live ON sandbox_profiles (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE sandbox_tools (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  backend text NOT NULL CHECK (backend <> ''), profile_id uuid NOT NULL REFERENCES sandbox_profiles (id), config jsonb NOT NULL DEFAULT '{}',
  enabled boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX sandbox_tools_owner_name_live ON sandbox_tools (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE harness_sessions (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid NOT NULL, owner_principal text NOT NULL,
  parent_key_id uuid REFERENCES api_keys (id), session_key_id uuid REFERENCES api_keys (id), harness text NOT NULL CHECK (harness <> ''),
  profile_id uuid NOT NULL REFERENCES sandbox_profiles (id), model_group_id uuid REFERENCES model_groups (id),
  status text NOT NULL CHECK (status IN ('creating','ready','running','idle','terminated','lost','expired')),
  native_session_id text, runner_id text, workspace_ref text,
  created_at timestamptz NOT NULL DEFAULT now(), expires_at timestamptz NOT NULL, last_turn_at timestamptz,
  heartbeat_at timestamptz, turn_started_at timestamptz,
  max_session_seconds integer NOT NULL CHECK (max_session_seconds > 0),
  billed_turns integer NOT NULL DEFAULT 0 CHECK (billed_turns >= 0), billed_seconds bigint NOT NULL DEFAULT 0 CHECK (billed_seconds >= 0),
  billing_op uuid, billing_event_at timestamptz, billing_catalog uuid, billing_overrides bigint CHECK (billing_overrides >= 0),
  billing_attempted_at timestamptz,
  CHECK ((billing_op IS NULL) = (billing_event_at IS NULL) AND (billing_op IS NULL) = (billing_catalog IS NULL) AND (billing_op IS NULL) = (billing_overrides IS NULL)),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id)
);
CREATE INDEX harness_sessions_team ON harness_sessions (team_id, status);
CREATE INDEX harness_sessions_status ON harness_sessions (status);
-- P9 智能路由、provider 预算路由与影子评估（§8.24）
CREATE TABLE router_profile_embeddings (
  profile_id uuid NOT NULL REFERENCES router_profiles (id), version bigint NOT NULL CHECK (version >= 1),
  utterance_idx integer NOT NULL CHECK (utterance_idx >= 0), route_name text NOT NULL, vector real[] NOT NULL CHECK (cardinality(vector) > 0),
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (profile_id, version, utterance_idx)
);
CREATE TABLE adaptive_router_cells (
  router_profile_id uuid NOT NULL REFERENCES router_profiles (id), request_type text NOT NULL CHECK (request_type IN
    ('code_generation','code_understanding','technical_design','analytical_reasoning','writing','factual_lookup','general')),
  model_group_id uuid NOT NULL REFERENCES model_groups (id),
  alpha_delta double precision NOT NULL DEFAULT 0, beta_delta double precision NOT NULL DEFAULT 0,
  total_samples bigint NOT NULL DEFAULT 0 CHECK (total_samples >= 0), updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (router_profile_id, request_type, model_group_id)
);
CREATE TABLE adaptive_router_sessions (
  router_profile_id uuid NOT NULL REFERENCES router_profiles (id), org_id uuid NOT NULL REFERENCES organizations (id),
  session_hash text NOT NULL CHECK (char_length(session_hash) <= 256), model_group_id uuid NOT NULL REFERENCES model_groups (id),
  classified_type text NOT NULL,
  misalignment_count integer NOT NULL DEFAULT 0, stagnation_count integer NOT NULL DEFAULT 0, disengagement_count integer NOT NULL DEFAULT 0,
  satisfaction_count integer NOT NULL DEFAULT 0, failure_count integer NOT NULL DEFAULT 0, loop_count integer NOT NULL DEFAULT 0,
  exhaustion_count integer NOT NULL DEFAULT 0, turn_count integer NOT NULL DEFAULT 0, last_processed_turn integer NOT NULL DEFAULT -1,
  clean_credit_awarded boolean NOT NULL DEFAULT false, terminal_status integer, last_activity_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (router_profile_id, org_id, session_hash, model_group_id)
);
CREATE INDEX adaptive_router_sessions_activity ON adaptive_router_sessions (last_activity_at);
CREATE TABLE smart_router_session_rollups (
  router_group_id uuid NOT NULL REFERENCES model_groups (id), principal_kind text NOT NULL CHECK (principal_kind IN ('api_key','user')),
  principal_id uuid NOT NULL, session_hash text NOT NULL CHECK (char_length(session_hash) <= 256),
  org_id uuid NOT NULL REFERENCES organizations (id), router_type text NOT NULL,
  first_turn_at timestamptz NOT NULL, last_turn_at timestamptz NOT NULL, last_group text NOT NULL, models jsonb NOT NULL DEFAULT '{}',
  turns integer NOT NULL DEFAULT 0, unordered_turns integer NOT NULL DEFAULT 0, covered_turns integer NOT NULL DEFAULT 0,
  cache_hits integer NOT NULL DEFAULT 0, same_turns integer NOT NULL DEFAULT 0, same_hits integer NOT NULL DEFAULT 0,
  first_visit_turns integer NOT NULL DEFAULT 0, first_visit_hits integer NOT NULL DEFAULT 0,
  return_turns integer NOT NULL DEFAULT 0, return_hits integer NOT NULL DEFAULT 0,
  return_expired_misses integer NOT NULL DEFAULT 0, return_within_ttl_misses integer NOT NULL DEFAULT 0,
  ttl_5m_turns integer NOT NULL DEFAULT 0, ttl_1h_turns integer NOT NULL DEFAULT 0, total_tokens bigint NOT NULL DEFAULT 0,
  cost numeric NOT NULL DEFAULT 0, saved_cost numeric NOT NULL DEFAULT 0,
  estimated_turns integer NOT NULL DEFAULT 0, estimated_actual_cost numeric NOT NULL DEFAULT 0, estimated_saved_cost numeric NOT NULL DEFAULT 0,
  estimated_baseline_models jsonb NOT NULL DEFAULT '{}', classifier_cost numeric NOT NULL DEFAULT 0,
  classifier_cost_recorded_turns integer NOT NULL DEFAULT 0, tier_turns jsonb NOT NULL DEFAULT '{}', baseline_models jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (router_group_id, principal_kind, principal_id, session_hash)
);
CREATE INDEX smart_router_session_rollups_last_turn ON smart_router_session_rollups (last_turn_at);
CREATE TABLE smart_router_daily_rollups (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, day date NOT NULL, principal_id uuid NOT NULL, user_id uuid,
  router_group_id uuid NOT NULL REFERENCES model_groups (id), org_id uuid NOT NULL REFERENCES organizations (id), router_type text NOT NULL,
  turns integer NOT NULL DEFAULT 0, total_tokens bigint NOT NULL DEFAULT 0, token_recorded_turns integer NOT NULL DEFAULT 0,
  cost numeric NOT NULL DEFAULT 0, saved_cost numeric NOT NULL DEFAULT 0,
  estimated_turns integer NOT NULL DEFAULT 0, estimated_actual_cost numeric NOT NULL DEFAULT 0, estimated_saved_cost numeric NOT NULL DEFAULT 0,
  classifier_cost numeric NOT NULL DEFAULT 0, classifier_cost_recorded_turns integer NOT NULL DEFAULT 0,
  UNIQUE NULLS NOT DISTINCT (day, principal_id, user_id, router_group_id)
);
-- 已折入 rollup 的 usage 事件（§8.24.7）：消费者按 outbox 至少一次投递，靠它保证每个事件只折入一次；按保留期清理
CREATE TABLE smart_router_rollup_events (
  event_id uuid PRIMARY KEY, event_at timestamptz NOT NULL, applied_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX smart_router_rollup_events_applied ON smart_router_rollup_events (applied_at);
CREATE TABLE autorouter_baseline_comparisons (
  scope text PRIMARY KEY, team_id uuid NOT NULL REFERENCES teams (id), key_id uuid, session_hash text NOT NULL CHECK (char_length(session_hash) <= 256),
  router_group_id uuid NOT NULL REFERENCES model_groups (id), initial_equivalent boolean NOT NULL,
  revision bigint NOT NULL DEFAULT 0, published_revision bigint NOT NULL DEFAULT 0, history text, attempted_at timestamptz,
  retired boolean NOT NULL DEFAULT false, updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX autorouter_baseline_comparisons_updated ON autorouter_baseline_comparisons (updated_at);
CREATE TABLE autorouter_baseline_observations (
  request_id uuid PRIMARY KEY, scope text NOT NULL, team_id uuid NOT NULL REFERENCES teams (id), started_at timestamptz NOT NULL,
  revision bigint NOT NULL, data text NOT NULL, publication text, conflicted boolean NOT NULL DEFAULT false
);
CREATE INDEX autorouter_baseline_observations_order ON autorouter_baseline_observations (scope, started_at, request_id);
-- 产品遥测报告（§8.23.12，ruling 130）：报告 JSON（schema_version=1）按窗口保存，keyset 按 (window_end, id) 读取；
-- 保留期由 platform_retention 按 created_at 清理（[retention] telemetry_report_days）
CREATE TABLE telemetry_reports (
  id uuid PRIMARY KEY, window_start timestamptz NOT NULL, window_end timestamptz NOT NULL CHECK (window_end >= window_start),
  report jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX telemetry_reports_window ON telemetry_reports (window_end, id);
CREATE INDEX telemetry_reports_created ON telemetry_reports (created_at);
CREATE TABLE shadow_eval_jobs (
  id uuid PRIMARY KEY, group_id uuid NOT NULL, owner_org uuid REFERENCES organizations (id),
  target_type text NOT NULL CHECK (target_type IN ('key','team','user')), target_id uuid NOT NULL,
  router_group_ids uuid[] NOT NULL CHECK (cardinality(router_group_ids) BETWEEN 1 AND 4), models text[] NOT NULL DEFAULT '{}',
  direction text NOT NULL CHECK (direction IN ('forward','reverse')), baseline_model text, judge_model text NOT NULL,
  shadow_percentage numeric NOT NULL CHECK (shadow_percentage >= 0.1 AND shadow_percentage <= 100),
  max_turns integer NOT NULL DEFAULT 10000 CHECK (max_turns > 0), max_budget numeric CHECK (max_budget > 0),
  created_at timestamptz NOT NULL DEFAULT now(), created_by_user_id uuid REFERENCES users (id), ends_at timestamptz NOT NULL,
  stopped_at timestamptz, stopped_by_user_id uuid REFERENCES users (id),
  CHECK ((direction = 'reverse') = (baseline_model IS NOT NULL))
);
CREATE UNIQUE INDEX shadow_eval_jobs_one_active_leg ON shadow_eval_jobs (target_type, target_id, direction) WHERE stopped_at IS NULL;
CREATE INDEX shadow_eval_jobs_group ON shadow_eval_jobs (group_id);
CREATE TABLE shadow_eval_attempts (
  id uuid PRIMARY KEY, job_id uuid NOT NULL REFERENCES shadow_eval_jobs (id), request_id uuid NOT NULL,
  outcome text NOT NULL CHECK (outcome IN ('real','shadow','tie','error')), router_group_id uuid REFERENCES model_groups (id),
  tier text, real_model text, shadow_model text, confidence double precision CHECK (confidence >= 0 AND confidence <= 1),
  judge_cost numeric NOT NULL DEFAULT 0, shadow_cost numeric NOT NULL DEFAULT 0, real_cost numeric,
  real_classifier_cost numeric, shadow_classifier_cost numeric,
  real_cache_hit boolean NOT NULL DEFAULT false, error text, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX shadow_eval_attempts_job ON shadow_eval_attempts (job_id);
CREATE UNIQUE INDEX shadow_eval_attempts_one_per_arm ON shadow_eval_attempts (job_id, request_id, router_group_id);
CREATE TABLE shadow_eval_funnel (
  job_id uuid PRIMARY KEY REFERENCES shadow_eval_jobs (id), not_sampled bigint NOT NULL DEFAULT 0 CHECK (not_sampled >= 0),
  unjudgeable bigint NOT NULL DEFAULT 0 CHECK (unjudgeable >= 0), shed bigint NOT NULL DEFAULT 0 CHECK (shed >= 0),
  withheld bigint NOT NULL DEFAULT 0 CHECK (withheld >= 0)
);
CREATE TABLE provider_budgets (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), provider text NOT NULL CHECK (provider <> ''),
  budget_limit numeric CHECK (budget_limit > 0), time_period text NOT NULL CHECK (time_period ~ '^[0-9]+(s|m|h|d|mo)$'),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE NULLS NOT DISTINCT (owner_org, provider)
);
-- 授权（D19）：P2 只有 model_group 资源列；后续阶段随资源表扩展资源列与 CHECK
-- MCP 核心表（§8.10.4；P7）：grants 的资源列需要它们，故位于 grants 之前
CREATE TABLE mcp_stdio_specs (
  id uuid PRIMARY KEY, name text NOT NULL CHECK (name ~ '^[a-z0-9_]+$'), version integer NOT NULL CHECK (version >= 1),
  spec jsonb NOT NULL, created_by_user_id uuid NOT NULL REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  deprecated_at timestamptz,
  UNIQUE (name, version)
);
CREATE TABLE mcp_openapi_specs (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL, source_url text, content text NOT NULL, content_sha256 bytea NOT NULL CHECK (octet_length(content_sha256) = 32),
  fetched_at timestamptz, created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE NULLS NOT DISTINCT (owner_org, name)
);
CREATE TABLE mcp_servers (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id),
  name text NOT NULL CHECK (name ~ '^[a-z0-9_]+$'), alias text CHECK (alias ~ '^[a-z0-9_]+$'), short_prefix text CHECK (short_prefix ~ '^[a-z0-9_]+$'),
  description text, instructions text, mcp_info jsonb NOT NULL DEFAULT '{}',
  transport text NOT NULL CHECK (transport IN ('http','sse','stdio','openapi')), url text,
  protocol_version text NOT NULL DEFAULT 'auto',
  stdio_spec_id uuid REFERENCES mcp_stdio_specs (id), openapi_spec_id uuid REFERENCES mcp_openapi_specs (id),
  auth jsonb NOT NULL, credential_id uuid REFERENCES credentials (id), oauth_client_id uuid,   -- oauth_client_id 外键在 mcp_oauth_clients 之后（循环引用）
  static_headers jsonb NOT NULL DEFAULT '{}', forward_headers text[] NOT NULL DEFAULT '{}',
  allowed_tools text[] NOT NULL DEFAULT '{}', disallowed_tools text[] NOT NULL DEFAULT '{}', allowed_params jsonb NOT NULL DEFAULT '{}',
  tool_display_names jsonb NOT NULL DEFAULT '{}', tool_descriptions jsonb NOT NULL DEFAULT '{}',
  disabled_capabilities text[] NOT NULL DEFAULT '{}' CHECK (disabled_capabilities <@ ARRAY['prompts','resources']::text[]),
  allow_sampling boolean NOT NULL DEFAULT false, allow_elicitation boolean NOT NULL DEFAULT false,
  sampling_default_model_group_id uuid REFERENCES model_groups (id),
  timeout_ms integer NOT NULL DEFAULT 60000 CHECK (timeout_ms > 0), max_concurrent_requests integer CHECK (max_concurrent_requests > 0), rpm integer CHECK (rpm > 0),
  visibility text NOT NULL DEFAULT 'granted' CHECK (visibility IN ('granted','all_keys')),
  network_exposure text NOT NULL DEFAULT 'public' CHECK (network_exposure IN ('public','internal_only')),
  byok jsonb NOT NULL DEFAULT '{}',
  approval_status text NOT NULL DEFAULT 'active' CHECK (approval_status IN ('active','pending_review','rejected','disabled')),
  submitted_by_user_id uuid REFERENCES users (id), submitted_at timestamptz, reviewed_by_user_id uuid REFERENCES users (id), reviewed_at timestamptz, review_notes text,
  public_listing boolean NOT NULL DEFAULT false, source_url text,
  variables jsonb NOT NULL DEFAULT '[]', allow_caller_credential_override boolean NOT NULL DEFAULT false, retry_read_only boolean NOT NULL DEFAULT false,
  -- 用户裁定 2026-12-04（33）：全局变量的值存在一个 integration_secret 凭证的加密 key/value 表里，与 credential_id 分开；同所有者规则与 credential_id 相同
  variables_credential_id uuid REFERENCES credentials (id),
  core_tools text[] NOT NULL DEFAULT '{}', token_validation jsonb, identity_binding jsonb,
  discovery_mode text CHECK (discovery_mode IN ('per_server','aggregate')), dcr_mode text CHECK (dcr_mode IN ('bridge','upstream','ephemeral','none')),
  config_version bigint NOT NULL DEFAULT 1 CHECK (config_version >= 1), version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  created_by_user_id uuid REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  updated_by_user_id uuid REFERENCES users (id), updated_at timestamptz NOT NULL DEFAULT now(), deleted_at timestamptz,
  CHECK (transport <> 'stdio' OR owner_org IS NULL),
  CHECK (transport NOT IN ('http','sse') OR url IS NOT NULL), CHECK ((transport = 'stdio') = (stdio_spec_id IS NOT NULL)),
  CHECK ((transport = 'openapi') = (openapi_spec_id IS NOT NULL))
);
CREATE UNIQUE INDEX mcp_servers_owner_name_live ON mcp_servers (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX mcp_servers_short_prefix_live ON mcp_servers (short_prefix) WHERE deleted_at IS NULL AND short_prefix IS NOT NULL;
-- jwt_signer 两阶段 kid 轮换（§8.10.9 E-JWT-4，用户裁定 2026-12-04）：current 是 mcp_servers.credential_id（唯一签名的 key），
-- 本表只存 next（已发布、不签名，每个 server 至多一个）与 retired（不签名；公钥发布到 publish_until 为止，之后行保留作记录）。
-- 晋升在一个事务内：next 的凭证成为 current，原 current 成为 retired，publish_until = 晋升时刻 + 重叠期。
CREATE TABLE mcp_signing_keys (
  id uuid PRIMARY KEY, server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE,
  credential_id uuid NOT NULL REFERENCES credentials (id) ON DELETE CASCADE,   -- 删除凭证即撤下该 key：next 消失，retired 的公钥提前停止发布
  state text NOT NULL CHECK (state IN ('next','retired')),
  created_by_user_id uuid REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  retired_at timestamptz, publish_until timestamptz,
  CHECK ((state = 'retired') = (retired_at IS NOT NULL)), CHECK ((state = 'retired') = (publish_until IS NOT NULL)),
  CHECK (publish_until IS NULL OR publish_until > retired_at)
);
CREATE UNIQUE INDEX mcp_signing_keys_one_next ON mcp_signing_keys (server_id) WHERE state = 'next';
CREATE INDEX mcp_signing_keys_server ON mcp_signing_keys (server_id, state);
-- 一个凭证一生只做一次签名 key：加入 next 时它不能是任何 live server 的 current，也不能已在本表（next 或 retired）；
-- 本唯一索引挡住并发加入，所以 retired 的私钥不会再成为任何 server 的 current。
CREATE UNIQUE INDEX mcp_signing_keys_credential_once ON mcp_signing_keys (credential_id);
CREATE TABLE mcp_toolsets (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL, description text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE NULLS NOT DISTINCT (owner_org, name)
);
CREATE TABLE access_groups (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL, description text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE NULLS NOT DISTINCT (owner_org, name)
);
-- P9 平台资源表（§8.23）：grants 的资源列需要它们，故位于 grants 之前。名称只在存活行中唯一（R4）
CREATE TABLE blobs (
  blob_id uuid NOT NULL, chunk_no integer NOT NULL CHECK (chunk_no >= 0),
  data bytea NOT NULL CHECK (octet_length(data) <= 8388608), sealed_by_team uuid NOT NULL REFERENCES teams (id),
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (blob_id, chunk_no)
);
CREATE TABLE prompts (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  source_kind text NOT NULL CHECK (source_kind IN ('inline','dotprompt','gitlab','bitbucket','generic_api','arize_phoenix','langfuse','humanloop')),
  source_config jsonb NOT NULL DEFAULT '{}', credential_id uuid REFERENCES credentials (id), tracked_refs text[] NOT NULL DEFAULT '{}',
  description text, managed_by text CHECK (managed_by IN ('seed')),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX prompts_owner_name_live ON prompts (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE prompt_versions (
  id uuid PRIMARY KEY, prompt_id uuid NOT NULL REFERENCES prompts (id), environment text NOT NULL DEFAULT 'development' CHECK (environment <> ''),
  version_no integer NOT NULL CHECK (version_no >= 1), template jsonb NOT NULL,
  content_hash text NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'), source_ref text, source_commit text,
  origin text NOT NULL CHECK (origin IN ('api','sync','on_demand')), created_by_user_id uuid REFERENCES users (id),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (prompt_id, environment, version_no)
);
-- 外部源 prompt 最近一次同步的结果：一源一行，每次同步覆盖写（P9 Task 54，设计 §8.23.1 与 §8.11.7 prompts/sync-status）。
-- error_summary 只取固定词表，不含厂商文本、URL 或凭证；last_success_at 在失败时保留上次成功时间。
CREATE TABLE prompt_sync_runs (
  prompt_id uuid PRIMARY KEY REFERENCES prompts (id),
  started_at timestamptz NOT NULL, finished_at timestamptz NOT NULL CHECK (finished_at >= started_at),
  outcome text NOT NULL CHECK (outcome IN ('success','failed')),
  refs integer NOT NULL CHECK (refs >= 1), failed_refs integer NOT NULL CHECK (failed_refs >= 0 AND failed_refs <= refs),
  error_summary text CHECK (error_summary IS NULL OR length(error_summary) <= 200),
  last_success_at timestamptz,
  CHECK ((outcome = 'success') = (failed_refs = 0)),
  CHECK ((outcome = 'failed') = (error_summary IS NOT NULL))
);
CREATE TABLE policies (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  version_no integer NOT NULL CHECK (version_no >= 1), status text NOT NULL CHECK (status IN ('draft','published','production')),
  parent_version_id uuid REFERENCES policies (id), inherit_policy_name text, description text,
  managed_by text CHECK (managed_by IN ('seed')),   -- P9：配置文件 seed 导入的策略不可经 API 修改
  guardrails_add text[] NOT NULL DEFAULT '{}', guardrails_remove text[] NOT NULL DEFAULT '{}',
  condition jsonb, pipeline jsonb, published_at timestamptz, production_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  UNIQUE NULLS NOT DISTINCT (owner_org, name, version_no)
);
CREATE UNIQUE INDEX policies_one_production ON policies (owner_org, name) NULLS NOT DISTINCT WHERE status = 'production';
CREATE TABLE policy_attachments (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), policy_name text NOT NULL CHECK (policy_name <> ''),
  is_global boolean NOT NULL DEFAULT false, team_patterns text[] NOT NULL DEFAULT '{}', key_patterns text[] NOT NULL DEFAULT '{}',
  model_patterns text[] NOT NULL DEFAULT '{}', tags text[] NOT NULL DEFAULT '{}', priority integer, is_default boolean NOT NULL DEFAULT false,
  scope_orgs uuid[] NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK (owner_org IS NULL OR cardinality(scope_orgs) = 0)
);
CREATE TABLE skills (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  team_id uuid REFERENCES teams (id), owner_principal text, display_title text, description text, instructions text,
  visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('private','public')),
  latest_version text, archive_blob_id uuid, archive_sha256 text CHECK (archive_sha256 ~ '^[0-9a-f]{64}$'),
  archive_size bigint CHECK (archive_size >= 0), metadata jsonb NOT NULL DEFAULT '{}', embedding real[], embedding_model text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK ((archive_blob_id IS NULL) = (archive_sha256 IS NULL) AND (archive_blob_id IS NULL) = (archive_size IS NULL))
);
CREATE UNIQUE INDEX skills_owner_name_live ON skills (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE search_tools (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  provider text NOT NULL CHECK (provider <> ''), credential_id uuid REFERENCES credentials (id),
  params jsonb NOT NULL DEFAULT '{}', info jsonb NOT NULL DEFAULT '{}',
  -- Ordered names of tools of the same owner tried after a failure proven unbilled; never itself, no
  -- cycle, at most [search] max_fallbacks (checked on write, user ruling 2026-12-04).
  fallbacks text[] NOT NULL DEFAULT '{}' CHECK (NOT (name = ANY (fallbacks))),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX search_tools_owner_name_live ON search_tools (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE claude_code_plugins (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name ~ '^[a-z0-9]+(-[a-z0-9]+)*$'),
  plugin_version text, description text, manifest jsonb NOT NULL, enabled boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX claude_code_plugins_owner_name_live ON claude_code_plugins (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE ui_plugins (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL CHECK (name <> ''),
  display_name text, url text NOT NULL CHECK (url <> ''), credential_id uuid REFERENCES credentials (id), enabled boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX ui_plugins_owner_name_live ON ui_plugins (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE TABLE memories (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid, user_id uuid REFERENCES users (id),
  key text NOT NULL CHECK (key <> ''), value_ciphertext bytea NOT NULL, dek_team_id uuid NOT NULL REFERENCES teams (id),
  metadata jsonb NOT NULL DEFAULT '{}', created_by_user_id uuid REFERENCES users (id),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  CHECK (num_nonnulls(team_id, user_id) >= 1),
  UNIQUE (org_id, key)
);
CREATE INDEX memories_org_key_prefix ON memories (org_id, key text_pattern_ops);
CREATE TABLE workflow_runs (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid NOT NULL, owner_principal text NOT NULL,
  session_id text NOT NULL, workflow_type text NOT NULL CHECK (workflow_type <> ''), status text NOT NULL DEFAULT 'pending' CHECK (status <> ''),
  input jsonb, output jsonb, metadata jsonb, next_seq bigint NOT NULL DEFAULT 1 CHECK (next_seq >= 1),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  UNIQUE (org_id, session_id)
);
CREATE INDEX workflow_runs_type_status ON workflow_runs (org_id, workflow_type, status);
CREATE TABLE workflow_events (
  id uuid PRIMARY KEY, run_id uuid NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
  event_type text NOT NULL CHECK (event_type <> ''), step_name text NOT NULL, sequence_number bigint NOT NULL CHECK (sequence_number >= 1),
  data jsonb, created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (run_id, sequence_number)
);
CREATE TABLE workflow_messages (
  id uuid PRIMARY KEY, run_id uuid NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
  role text NOT NULL CHECK (role <> ''), content text NOT NULL, sequence_number bigint NOT NULL CHECK (sequence_number >= 1),
  session_id text, created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (run_id, sequence_number)
);
CREATE TABLE grants (
  id uuid PRIMARY KEY, model_group_id uuid REFERENCES model_groups (id),
  mcp_server_id uuid REFERENCES mcp_servers (id), mcp_toolset_id uuid REFERENCES mcp_toolsets (id), access_group_id uuid REFERENCES access_groups (id),
  search_tool_id uuid REFERENCES search_tools (id), claude_code_plugin_id uuid REFERENCES claude_code_plugins (id),
  prompt_id uuid REFERENCES prompts (id), skill_id uuid REFERENCES skills (id), agent_id uuid REFERENCES agents (id),
  sandbox_profile_id uuid REFERENCES sandbox_profiles (id),
  org_id uuid REFERENCES organizations (id), team_id uuid REFERENCES teams (id), project_id uuid REFERENCES projects (id),
  created_by_user_id uuid NOT NULL REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(model_group_id, mcp_server_id, mcp_toolset_id, access_group_id, search_tool_id, claude_code_plugin_id, prompt_id, skill_id,
    agent_id, sandbox_profile_id) = 1),
  CHECK (num_nonnulls(org_id, team_id, project_id) = 1),
  UNIQUE NULLS NOT DISTINCT (model_group_id, mcp_server_id, mcp_toolset_id, access_group_id, search_tool_id, claude_code_plugin_id, prompt_id, skill_id,
    agent_id, sandbox_profile_id, org_id, team_id, project_id)
);
CREATE TABLE audit_log (
  id uuid PRIMARY KEY, at timestamptz NOT NULL DEFAULT clock_timestamp(), actor_kind text NOT NULL CHECK (actor_kind IN ('user','key','master_key','system')),
  actor_id text NOT NULL, action text NOT NULL, target_kind text NOT NULL, target_id text NOT NULL, org_id uuid, details jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX audit_log_org_at ON audit_log (org_id, at);
CREATE INDEX audit_log_at ON audit_log (at);   -- 授权高水位启动校验 max(at)（§8.17.7）
-- bootstrap 状态（D29）：行不存在 = uninitialized
CREATE TABLE bootstrap_state (id smallint PRIMARY KEY CHECK (id = 1), initialized_at timestamptz NOT NULL DEFAULT now(), initialized_by_user_id uuid NOT NULL REFERENCES users (id));
CREATE TABLE team_deks (
  team_id uuid PRIMARY KEY REFERENCES teams (id), wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE INDEX team_deks_kek ON team_deks (kek_id);
-- 延迟效果（§6.1、§8.16）：与级联删除同一事务写入，由 leader 任务在前置条件满足后执行并置 completed_at
-- [实现期回写 2026-12-06：组织私有凭证 crypto-shred]：kind = org_credential_shred 按组织登记（org_id），在组织删除的同一事务写入
CREATE TABLE deferred_effects (
  kind text NOT NULL CHECK (kind IN ('dek_crypto_shred','org_credential_shred')),
  team_id uuid REFERENCES teams (id),
  org_id uuid REFERENCES organizations (id),
  created_at timestamptz NOT NULL DEFAULT now(), completed_at timestamptz,
  CHECK ((kind = 'dek_crypto_shred' AND team_id IS NOT NULL AND org_id IS NULL)
         OR (kind = 'org_credential_shred' AND org_id IS NOT NULL AND team_id IS NULL))
);
CREATE UNIQUE INDEX deferred_effects_team ON deferred_effects (kind, team_id) WHERE team_id IS NOT NULL;
CREATE UNIQUE INDEX deferred_effects_org ON deferred_effects (kind, org_id) WHERE org_id IS NOT NULL;
CREATE INDEX deferred_effects_pending ON deferred_effects (kind, team_id) WHERE completed_at IS NULL AND team_id IS NOT NULL;
CREATE INDEX deferred_effects_org_pending ON deferred_effects (kind, org_id) WHERE completed_at IS NULL AND org_id IS NOT NULL;
CREATE TABLE kek_state (
  id smallint PRIMARY KEY CHECK (id = 1), active_kek_id text NOT NULL, target_kek_id text,
  phase text NOT NULL DEFAULT 'idle' CHECK (phase IN ('idle','waiting_for_instances','rewrapping')),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((phase = 'idle' AND target_kek_id IS NULL)
      OR (phase = 'waiting_for_instances' AND target_kek_id IS NOT NULL AND target_kek_id <> active_kek_id)
      OR (phase = 'rewrapping' AND target_kek_id = active_kek_id))
);
CREATE TABLE catalog_versions (
  id uuid PRIMARY KEY, doc_kind text NOT NULL CHECK (doc_kind IN ('price_catalog','beta_headers')),
  content_sha256 text NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'), content_gz bytea NOT NULL,
  specs_sha256 text NOT NULL CHECK (specs_sha256 ~ '^[0-9a-f]{64}$'),
  entry_count integer NOT NULL CHECK (entry_count >= 0), load_report jsonb NOT NULL,
  source text NOT NULL CHECK (source IN ('embedded','remote')), source_url text,
  is_active boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(), activated_at timestamptz,
  UNIQUE (doc_kind, content_sha256, specs_sha256), CHECK ((source = 'remote') = (source_url IS NOT NULL))
);
CREATE UNIQUE INDEX catalog_versions_one_active ON catalog_versions (doc_kind) WHERE is_active;
-- 价格版本固定的 provider spec 契约（§7.4.3，P3 D26）
CREATE TABLE catalog_provider_specs (
  catalog_version_id uuid NOT NULL REFERENCES catalog_versions (id), spec_id text NOT NULL,
  spec_hash text NOT NULL CHECK (spec_hash ~ '^[0-9a-f]{64}$'), content text NOT NULL,
  PRIMARY KEY (catalog_version_id, spec_id)
);
-- Anthropic beta header 目录的定时刷新（§8.23.19）：有行即已配置；`last_run_at` 与 `last_error` 由领导任务在每次拉取尝试后写入，状态对全部实例一致
CREATE TABLE beta_header_schedule (
  id smallint PRIMARY KEY CHECK (id = 1), interval_hours integer NOT NULL CHECK (interval_hours BETWEEN 1 AND 8760),
  last_run_at timestamptz, last_error text, updated_at timestamptz NOT NULL DEFAULT now()
);
-- P5 Task 12：运行时追加 spec 的 attested 证明（§7.4.6），按 spec 内容 hash 一行
CREATE TABLE provider_spec_attestations (
  spec_id text NOT NULL, spec_hash bytea NOT NULL CHECK (octet_length(spec_hash) = 32),
  attested_by uuid NOT NULL REFERENCES users (id), contract_evidence jsonb NOT NULL,
  attested_at timestamptz NOT NULL DEFAULT now(),
  breach_flagged_at timestamptz,
  PRIMARY KEY (spec_id, spec_hash)
);
-- P5 Task 4：免费额度计数（§6.4 search_free_requests、§8.23.9），只在结算事务内扣减
CREATE TABLE free_quota_counters (
  credential_id uuid NOT NULL REFERENCES credentials (id), shared_group text NOT NULL,
  period_start timestamptz NOT NULL, used bigint NOT NULL CHECK (used >= 0),
  PRIMARY KEY (credential_id, shared_group, period_start)
);
CREATE TABLE price_override_versions (
  revision bigint PRIMARY KEY CHECK (revision >= 0), content jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
-- P5 Task 18 (E-P5T18-5): xAI image generation output rates from https://docs.x.ai/docs/models, fetched 2026-11-11, pending live verification (live register section 32). The catalog rows carry only input_cost_per_image.
INSERT INTO price_override_versions (revision, content) VALUES (0, '{"model_price_overrides": {"xai/grok-imagine-image": {"output_cost_per_image": 0.02}, "xai/grok-imagine-image-2.0": {"output_cost_per_image": 0.04}}}');
-- 补价重算进度（§8.4.2.3，P3 D26）：已处理到的覆盖价版本
CREATE TABLE price_backfill_state (
  id smallint PRIMARY KEY CHECK (id = 1), overrides_revision bigint NOT NULL DEFAULT 0,
  updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO price_backfill_state (id, overrides_revision, updated_at) VALUES (1, 0, now());
CREATE TABLE job_runs (
  job_name text PRIMARY KEY, leader_epoch bigint NOT NULL DEFAULT 0 CHECK (leader_epoch >= 0),
  leader_instance_id uuid, elected_at timestamptz, last_started_at timestamptz, last_success_at timestamptz,
  last_error text, consecutive_failures integer NOT NULL DEFAULT 0, total_failures bigint NOT NULL DEFAULT 0
);
CREATE TABLE instance_heartbeats (
  instance_id uuid PRIMARY KEY, role text NOT NULL CHECK (role IN ('all','data-plane','admin')),
  binary_version text NOT NULL, schema_sha256 text NOT NULL, kek_ids text[] NOT NULL,
  applied_revisions jsonb NOT NULL, ready boolean NOT NULL,
  started_at timestamptz NOT NULL, last_seen_at timestamptz NOT NULL
);
CREATE INDEX instance_heartbeats_last_seen ON instance_heartbeats (last_seen_at);
CREATE TABLE seed_imports (
  seed_sha256 text PRIMARY KEY CHECK (seed_sha256 ~ '^[0-9a-f]{64}$'),
  instance_id uuid NOT NULL, imported_at timestamptz NOT NULL DEFAULT now()
);

-- 计费账本（§8.7、§8.7.1、§9；P2 D3、D4、D21–D23）
CREATE TABLE billing_operations (
  id uuid PRIMARY KEY,
  request_id uuid NOT NULL,
  attempt_index integer NOT NULL CHECK (attempt_index BETWEEN 0 AND 65535),
  part_index bigint NOT NULL CHECK (part_index BETWEEN 0 AND 4294967295),
  slot integer NOT NULL CHECK (slot BETWEEN 0 AND 65535),
  role text NOT NULL CHECK (role IN ('primary','attached','storage_accrual')),
  attached_role text CHECK (attached_role IN ('guardrail_pre','guardrail_during','guardrail_post','guardrail_logging',
    'router_classifier','router_embedding','cache_embedding','tool_filter_embedding','compaction','rag_embedding','rag_rerank','rag_vector_search')),
  parent_operation_id uuid,                  -- 逻辑引用，不建外键：父子可能在不同批次归档（Task 12）
  captured_model text,                       -- P8 D13：租约恢复事件按该模型补价
  event_controls jsonb,                      -- P8 Task 16b：请求的 no-log、禁用目的地与脱敏旗标，准入时写入，NULL 表示请求没有提出；读不出按 no-log 处理（fail closed）
  charge_policy text NOT NULL CHECK (charge_policy IN ('billable','metered_only')),
  origin text NOT NULL CHECK (origin IN ('user','router_classifier','router_embedding','compaction','shadow_eval','judge',
    'harness','rag_subcall','estimator','probe','policy_template_assist','system')),
  settlement_contract text NOT NULL CHECK (settlement_contract IN ('metered','price_contract')),
  state text NOT NULL CHECK (state IN ('reserved','dispatched','async_pending','uncertain','settled','cancelled')),
  settlement_basis text CHECK (settlement_basis IN ('authoritative','proven_zero','contract_estimated','partial_evidence','unknown')),
  resolved_by_resolution boolean NOT NULL DEFAULT false,
  org_id uuid NOT NULL, team_id uuid NOT NULL, project_id uuid, key_id uuid, user_id uuid, end_user_id uuid,
  membership_id uuid,                        -- 结算的 membership rollup 作用域（D22）
  tags text[] NOT NULL DEFAULT '{}',
  tag_ids uuid[] NOT NULL DEFAULT '{}',      -- 与 tags 逐项对应；tag rollup 以 id 为 scope_id（名称只在组织内唯一，D22）
  resource_kind text NOT NULL, resource_id uuid NOT NULL, deployment_id uuid REFERENCES deployments (id), provider text,
  -- 用户裁定 35（2026-12-04）：operation 的父资源，工具调用为所在的 mcp_server；资源预算覆盖自身资源与以它为父资源的 operation（§8.2 covers 规则）
  parent_resource_kind text, parent_resource_id uuid,
  catalog_version_id uuid NOT NULL REFERENCES catalog_versions (id),
  overrides_revision bigint NOT NULL REFERENCES price_override_versions (revision),
  upper_bound numeric NOT NULL CHECK (upper_bound >= 0), bound_units jsonb NOT NULL,
  period_anchor timestamptz NOT NULL, event_id uuid NOT NULL UNIQUE, event_at timestamptz NOT NULL,
  priced_at timestamptz,                     -- 上界定价时刻：成本调整（margin/discount）在该时刻解析，结算、恢复与补价沿用同一时刻，保证上界不小于结算额；旧行为 NULL（按 event_at 解析）
  lease_owner uuid, lease_generation bigint NOT NULL DEFAULT 0 CHECK (lease_generation >= 0), lease_until timestamptz,
  -- 恢复领取时写入的下次尝试时刻（E-FR-1 ⑥）：处理失败的行在此之前不再被领取，不阻塞其他行
  recovery_retry_at timestamptz,
  -- 租约首次被接管（恢复或人工核对）时记录的前任属主与接管时刻；`worker_is_gone` 以此判定原 worker 已终止（设计 §8.7、E-T11-1）。bump_lease 覆盖 lease_owner，故前任属主必须另存；只记第一次接管
  taken_over_from uuid, taken_over_at timestamptz,
  dispatched_at timestamptz, terminal_at timestamptz,
  settled_amount numeric CHECK (settled_amount >= 0), evidence jsonb, response_saved boolean NOT NULL DEFAULT false,
  async_job_id uuid, session_id text,
  realtime boolean NOT NULL DEFAULT false,   -- P8 Task 66：realtime 会话的 operation 由会话边界结算，挂起检测（llm_requests_hanging）排除；写入点随 realtime 会话准入
  response_id text,                          -- P4：background 租约恢复据此定位 responses 行（Task 9）
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  UNIQUE (request_id, attempt_index, part_index, slot),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  CHECK ((role = 'attached') = (attached_role IS NOT NULL)),
  CHECK ((parent_resource_kind IS NULL) = (parent_resource_id IS NULL)),
  CHECK (cardinality(tag_ids) = cardinality(tags)),
  CHECK (state <> 'settled' OR settlement_basis IS NOT NULL OR resolved_by_resolution),
  CHECK (NOT resolved_by_resolution OR state = 'settled'),
  CHECK ((state IN ('settled','cancelled')) = (terminal_at IS NOT NULL)),
  CHECK (state <> 'dispatched' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL AND dispatched_at IS NOT NULL))
);
CREATE INDEX billing_operations_hanging ON billing_operations (state, dispatched_at);
CREATE INDEX billing_operations_lease ON billing_operations (lease_until) WHERE state IN ('reserved','dispatched');
CREATE INDEX billing_operations_open_event_at ON billing_operations (event_at) WHERE state NOT IN ('settled','cancelled');
CREATE INDEX billing_operations_terminal ON billing_operations (terminal_at) WHERE state IN ('settled','cancelled');
CREATE INDEX billing_operations_response ON billing_operations (response_id) WHERE response_id IS NOT NULL;

CREATE TABLE billing_operations_archive (
  request_month date NOT NULL, operation_id uuid NOT NULL, request_id uuid NOT NULL,
  attempt_index integer NOT NULL, part_index bigint NOT NULL, slot integer NOT NULL,
  final_state text NOT NULL CHECK (final_state IN ('settled','cancelled')), terminal_at timestamptz NOT NULL,
  archived_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (request_month, operation_id),
  UNIQUE (request_month, request_id, attempt_index, part_index, slot)
) PARTITION BY RANGE (request_month);
CREATE TABLE billing_operations_archive_default PARTITION OF billing_operations_archive DEFAULT;
-- 按 operation_id 的墓碑索引（不分区，R9）：结算/证据提交在主表未命中时以主键查它；与归档同事务写入
CREATE TABLE billing_operation_tombstones (
  operation_id uuid PRIMARY KEY, request_month date NOT NULL,
  final_state text NOT NULL CHECK (final_state IN ('settled','cancelled')), settled_amount numeric CHECK (settled_amount >= 0)
);

CREATE TABLE billing_resolutions (
  id uuid PRIMARY KEY, operation_id uuid NOT NULL,   -- 不建外键：operation 归档后核对记录永久保留（§8.7.1）
  decision text NOT NULL CHECK (decision IN ('settled','not_executed')),
  verified_amount numeric CHECK (verified_amount >= 0), evidence jsonb NOT NULL, actor_user_id uuid NOT NULL,
  amount_before numeric NOT NULL, amount_after numeric NOT NULL, created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CHECK ((decision = 'settled') = (verified_amount IS NOT NULL))
);
-- P10 Task 46b：账本导入的整条记录摘要（含 extra_scopes）；重复导入以摘要比对，内容不同为冲突，不覆盖
CREATE TABLE billing_import_records (
  operation_id uuid PRIMARY KEY,   -- 不建外键：operation 归档后记录保留
  record_sha256 bytea NOT NULL CHECK (octet_length(record_sha256) = 32),
  imported_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE budget_accounts (
  id uuid PRIMARY KEY,                       -- domain::limits::account_id（D4）
  scope_kind text NOT NULL CHECK (scope_kind IN ('key','project','team','membership','org','end_user','tag','model_group',
    'agent_session','mcp_server','shadow_eval_job')),
  scope_id text NOT NULL, resource_kind text, resource_id uuid,
  period_type text NOT NULL CHECK (period_type IN ('day','week','month','total')), period_start date NOT NULL,
  hard_limit numeric CHECK (hard_limit >= 0), soft_limit numeric CHECK (soft_limit >= 0), policy_version bigint NOT NULL,
  settled numeric NOT NULL DEFAULT 0 CHECK (settled >= 0), reserved numeric NOT NULL DEFAULT 0 CHECK (reserved >= 0),
  adjustments numeric NOT NULL DEFAULT 0 CHECK (adjustments >= 0),
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(), updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CHECK ((resource_kind IS NULL) = (resource_id IS NULL)),
  UNIQUE NULLS NOT DISTINCT (scope_kind, scope_id, resource_kind, resource_id, period_type, period_start)
);
CREATE TABLE budget_reservations (
  operation_id uuid NOT NULL REFERENCES billing_operations (id), account_id uuid NOT NULL REFERENCES budget_accounts (id),
  amount numeric NOT NULL CHECK (amount >= 0),
  state text NOT NULL DEFAULT 'held' CHECK (state IN ('held','settled','released')),
  settled_amount numeric CHECK (settled_amount >= 0),
  PRIMARY KEY (operation_id, account_id),
  CHECK ((state = 'settled') = (settled_amount IS NOT NULL))
);
CREATE INDEX budget_reservations_account ON budget_reservations (account_id) WHERE state = 'held';
-- 空闲 agent 会话的预算账户回收（§8.23.7，D-S1）按最久未动的账户顺序扫描
CREATE INDEX budget_accounts_agent_session_idle ON budget_accounts (updated_at) WHERE scope_kind = 'agent_session';
CREATE TABLE budget_adjustments (
  id uuid PRIMARY KEY, account_id uuid NOT NULL REFERENCES budget_accounts (id), amount numeric NOT NULL CHECK (amount > 0),
  reason text NOT NULL CHECK (length(reason) BETWEEN 1 AND 1000), actor_user_id uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
-- deployment_id 为 NULL 的行是组织级积压：无 deployment 的计量操作进入 uncertain 时计入（E-FR-1 ⑥）
CREATE TABLE billing_backlog (
  org_id uuid NOT NULL, deployment_id uuid, uncertain_count bigint NOT NULL DEFAULT 0 CHECK (uncertain_count >= 0),
  UNIQUE NULLS NOT DISTINCT (org_id, deployment_id)
);
-- 超出目录/契约上界的上游用量（§8.2，R8）：暂停该 deployment 的硬预算准入，直至管理员清除（P2 用例层，HTTP 在 P10）
CREATE TABLE deployment_contract_pauses (
  deployment_id uuid PRIMARY KEY REFERENCES deployments (id), operation_id uuid NOT NULL, meters jsonb NOT NULL,
  paused_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE spend_events (
  event_at timestamptz NOT NULL, event_id uuid NOT NULL, operation_id uuid NOT NULL,
  request_id uuid NOT NULL, attempt_index integer NOT NULL, part_index bigint NOT NULL, slot integer NOT NULL,
  role text NOT NULL, attached_role text, origin text NOT NULL, parent_operation_id uuid, parent_request_id uuid,
  org_id uuid NOT NULL, team_id uuid NOT NULL, project_id uuid, key_id uuid, user_id uuid, end_user_id uuid,
  tags text[] NOT NULL DEFAULT '{}',
  resource_kind text NOT NULL, resource_id uuid NOT NULL, deployment_id uuid, provider text,
  charge_policy text NOT NULL, settlement_basis text, status text NOT NULL CHECK (status IN ('settled','resolved')),
  catalog_version_id uuid NOT NULL, overrides_revision bigint NOT NULL,
  cost numeric NOT NULL CHECK (cost >= 0), price_missing boolean NOT NULL,
  detail jsonb NOT NULL, cost_breakdown jsonb NOT NULL, evidence jsonb,
  credential_source text, controls_used jsonb NOT NULL DEFAULT '[]',
  event_controls jsonb,   -- 随 operation 复制，补价事件沿用
  -- P3 D26：补价事件（§8.4.2.3）、requested/served group（§6.3）、缓存命中与 mock（§8.5、A.3.13.6）、路由决策（§8.14.1）
  kind text NOT NULL DEFAULT 'usage' CHECK (kind IN ('usage','spend_adjustment')), adjusts_event_id uuid,
  requested_group_id uuid, served_group_id uuid, cache_hit boolean NOT NULL DEFAULT false,
  mock boolean NOT NULL DEFAULT false, routing_decision jsonb,
  free_units bigint NOT NULL DEFAULT 0 CHECK (free_units >= 0),
  agent_actor_id uuid, agent_target_id uuid, agent_billing_id uuid,   -- P9（§8.23.7）：agent 归因，写入点在 P9 Task 30
  baseline_cost numeric, saved_spend numeric,   -- P9（§8.24.7）：仅展示，不进预算；NULL = 不估计
  CHECK ((kind = 'spend_adjustment') = (adjusts_event_id IS NOT NULL)),
  PRIMARY KEY (event_at, event_id)
) PARTITION BY RANGE (event_at);
CREATE TABLE spend_events_default PARTITION OF spend_events DEFAULT;
CREATE INDEX spend_events_request ON spend_events (request_id);
CREATE INDEX spend_events_tags ON spend_events USING gin (tags);
-- 补价幂等键（D37）：spend_events 分区表的唯一索引必须含分区键，"每个原事件每个覆盖版本一次"只能放在不分区的表中，与调整事件同事务 ON CONFLICT DO NOTHING
CREATE TABLE price_backfill_applied (
  adjusts_event_id uuid NOT NULL, overrides_revision bigint NOT NULL,
  adjustment_event_id uuid NOT NULL, applied_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (adjusts_event_id, overrides_revision)
);

CREATE TABLE spend_rollups (
  scope_type text NOT NULL CHECK (scope_type IN ('key','team','org','org_team','project','membership','end_user','tag')),   -- org_team 的 scope_id 是 `<org_id>:<team_id>`（两段 ULID），每个 operation 恰好一行，供 FOCUS 导出带出组织与团队两列
  scope_id text NOT NULL, period_type text NOT NULL CHECK (period_type IN ('day','month')), period_start date NOT NULL,
  resource_kind text NOT NULL, resource_id uuid NOT NULL, provider text NOT NULL,
  cost numeric NOT NULL DEFAULT 0, metered_only_cost numeric NOT NULL DEFAULT 0,
  input_tokens bigint NOT NULL DEFAULT 0, output_tokens bigint NOT NULL DEFAULT 0,
  cache_read_tokens bigint NOT NULL DEFAULT 0, cache_write_tokens bigint NOT NULL DEFAULT 0, requests bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider)
);

CREATE TABLE event_outbox (
  created_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, event_id uuid NOT NULL UNIQUE,
  kind text NOT NULL CHECK (kind IN ('usage','usage_failed','budget_alert','key_lifecycle','admin_audit','uncertain_backlog',
    'failed_tracking_spend','contract_overage','end_user_capacity','ops','license','identity','guardrail_verdict','alert','mcp','request_end',
    'external_log')),   -- 与 D21 的清单逐项一致（R10）；license、identity 见 P6 D33，guardrail_verdict、alert、mcp 见 P8 Task 1，request_end 见设计 §8.19.4，external_log 见设计 §8.19.5（裁定 53）
  org_id uuid, team_id uuid, metadata jsonb NOT NULL, payload_ref uuid, dedup_key text,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE UNIQUE INDEX event_outbox_dedup ON event_outbox (dedup_key) WHERE dedup_key IS NOT NULL;

-- P8 §8.19.3 两段式流水线：排序器（选主）把 event_outbox 搬入有序的 event_log。
-- seq 在持有 event_log_watermark 单行 FOR UPDATE 的事务内按 high + row_number() 分配，回滚不留号（D3）。
CREATE TABLE event_log (
  seq bigint NOT NULL, event_day date NOT NULL, event_id uuid NOT NULL, kind text NOT NULL,
  org_id uuid, team_id uuid, key_id uuid, metadata jsonb NOT NULL, payload_ref uuid,
  sequenced_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  enqueued_at timestamptz NOT NULL DEFAULT clock_timestamp(),   -- 取自 event_outbox.created_at，排序后 outbox 行被删除，滞后 sequenced_at - enqueued_at（adr_007 G6c）仅靠此列可读
  PRIMARY KEY (event_day, seq)
) PARTITION BY RANGE (event_day);
CREATE TABLE event_log_default PARTITION OF event_log DEFAULT;
CREATE INDEX event_log_seq ON event_log (seq);
CREATE INDEX event_log_org_seq ON event_log (org_id, seq);
CREATE TABLE event_log_watermark (
  singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
  high bigint NOT NULL CHECK (high >= 0), leader_epoch bigint NOT NULL CHECK (leader_epoch >= 0)
);
INSERT INTO event_log_watermark (singleton, high, leader_epoch) VALUES (true, 0, 0);
-- 持久去重（D12）：唯一约束不能放在按日分区的 event_log 上，独立小表承载；过期行由 EventLogRetention 清理
CREATE TABLE event_dedup (
  dedup_key text PRIMARY KEY, first_seq bigint NOT NULL, expires_at timestamptz NOT NULL
);
CREATE INDEX event_dedup_expiry ON event_dedup (expires_at);
-- 正文密文（§8.19.4、§8.19.8）：默认不写；脱敏先于加密，按 team 的 DEK 封存
CREATE TABLE event_payloads (
  payload_ref uuid NOT NULL, event_day date NOT NULL, team_id uuid NOT NULL, sealed bytea NOT NULL,
  redaction_version integer NOT NULL CHECK (redaction_version >= 0), expires_at timestamptz NOT NULL,
  PRIMARY KEY (event_day, payload_ref)
) PARTITION BY RANGE (event_day);
CREATE TABLE event_payloads_default PARTITION OF event_payloads DEFAULT;
CREATE INDEX event_payloads_ref ON event_payloads (payload_ref);
CREATE INDEX event_payloads_expiry ON event_payloads (expires_at);

-- 租户出站集成（§8.19.3、§8.19.5）。status 只表达管理员意图，系统状态只在 integration_cursors.state（D22）
CREATE TABLE integrations (
  id uuid PRIMARY KEY,
  scope text NOT NULL CHECK (scope IN ('global','org','team','key')),
  org_id uuid REFERENCES organizations (id), team_id uuid REFERENCES teams (id), key_id uuid REFERENCES api_keys (id),
  kind text NOT NULL CHECK (kind <> ''), name text NOT NULL CHECK (name <> ''), config jsonb NOT NULL DEFAULT '{}',
  credential_id uuid REFERENCES credentials (id), event_kinds text[] NOT NULL DEFAULT '{}',
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','paused')),
  suppress_inherited boolean NOT NULL DEFAULT false,
  content text NOT NULL DEFAULT 'none' CHECK (content IN ('none','redacted','full')),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), created_by text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((scope = 'global' AND org_id IS NULL AND team_id IS NULL AND key_id IS NULL)
      OR (scope = 'org' AND org_id IS NOT NULL AND team_id IS NULL AND key_id IS NULL)
      OR (scope = 'team' AND org_id IS NOT NULL AND team_id IS NOT NULL AND key_id IS NULL)
      OR (scope = 'key' AND org_id IS NOT NULL AND team_id IS NOT NULL AND key_id IS NOT NULL)),
  UNIQUE (org_id, name)
);
CREATE UNIQUE INDEX integrations_global_name ON integrations (name) WHERE scope = 'global';
CREATE TABLE integration_cursors (
  integration_id uuid PRIMARY KEY REFERENCES integrations (id) ON DELETE CASCADE,
  cursor_seq bigint NOT NULL DEFAULT 0 CHECK (cursor_seq >= 0),
  state text NOT NULL DEFAULT 'active' CHECK (state IN ('active','stalled','misconfigured','deferred_unlicensed')),
  lease_owner uuid, lease_epoch bigint NOT NULL DEFAULT 0, lease_until timestamptz,
  consecutive_failures integer NOT NULL DEFAULT 0 CHECK (consecutive_failures >= 0),
  next_attempt_at timestamptz NOT NULL DEFAULT now(),
  breaker_state text NOT NULL DEFAULT 'closed' CHECK (breaker_state IN ('closed','open','half_open')),
  breaker_window_start timestamptz, breaker_window_total integer NOT NULL DEFAULT 0 CHECK (breaker_window_total >= 0),
  breaker_window_failed integer NOT NULL DEFAULT 0 CHECK (breaker_window_failed >= 0), last_error text
);
CREATE INDEX integration_cursors_claim ON integration_cursors (next_attempt_at) WHERE state IN ('active','deferred_unlicensed');
-- DLQ 的 event 是元数据副本、无正文（D24），event_log 过期后 replay 仍可重发
CREATE TABLE integration_dlq (
  integration_id uuid NOT NULL REFERENCES integrations (id) ON DELETE CASCADE, seq bigint NOT NULL, event_id uuid NOT NULL,
  event jsonb NOT NULL, reason text NOT NULL, attempts integer NOT NULL CHECK (attempts >= 0),
  failed_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (integration_id, seq)
);
CREATE TABLE integration_gaps (
  integration_id uuid NOT NULL REFERENCES integrations (id) ON DELETE CASCADE,
  from_seq bigint NOT NULL, to_seq bigint NOT NULL, reason text NOT NULL CHECK (reason IN ('retention','deferred_evicted')),
  recorded_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (integration_id, from_seq),
  CHECK (to_seq >= from_seq)
);
CREATE TABLE export_runs (
  integration_id uuid NOT NULL REFERENCES integrations (id) ON DELETE CASCADE,
  window_start timestamptz NOT NULL, window_end timestamptz NOT NULL, status text NOT NULL, row_count bigint NOT NULL DEFAULT 0,
  started_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
  PRIMARY KEY (integration_id, window_start)
);
CREATE TABLE export_requests (
  integration_id uuid PRIMARY KEY REFERENCES integrations (id) ON DELETE CASCADE,
  requested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE plugins (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), kind text NOT NULL CHECK (kind ~ '^[a-z][a-z0-9_]*$'), enabled boolean NOT NULL DEFAULT true,
  position integer NOT NULL CHECK (position >= 0), params jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(params) = 'object'), credential_id uuid REFERENCES credentials (id),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)   -- P10: plugin instance configuration is edited with If-Match
);
CREATE TABLE plugin_consents (
  org_id uuid NOT NULL REFERENCES organizations (id),
  target_kind text NOT NULL CHECK (target_kind IN ('plugin','integration','guardrail')), target_id uuid NOT NULL,
  data_categories text[] NOT NULL DEFAULT '{}', consented_at timestamptz NOT NULL DEFAULT now(), consented_by text NOT NULL,
  PRIMARY KEY (org_id, target_kind, target_id)
);

-- guardrail（§8.20.1）。guardrail_results 与 guardrail_rollups 不存命中原文
CREATE TABLE guardrail_configs (
  id uuid PRIMARY KEY, name text NOT NULL CHECK (name <> ''), driver text NOT NULL, group_name text, modes text[] NOT NULL,
  params jsonb NOT NULL DEFAULT '{}', credential_id uuid REFERENCES credentials (id),
  default_on boolean NOT NULL DEFAULT false, enforced boolean NOT NULL DEFAULT false, priority integer NOT NULL DEFAULT 0,
  weight integer NOT NULL DEFAULT 1, run_in_parallel boolean NOT NULL DEFAULT false, scan_raw_request boolean NOT NULL DEFAULT false,
  stream_policy text, on_unreachable text, on_error text, timeout_ms integer CHECK (timeout_ms > 0),
  num_retries integer CHECK (num_retries >= 0), price_override jsonb, in_spend boolean,   -- NULL = 驱动声明的缺省（Metering.in_spend），非空 = 实例显式取值
  logging_only boolean NOT NULL DEFAULT false,   -- P8 Task 43：true = 只在事后由 logging_only 消费者检查，永不阻断请求
  owner_org uuid REFERENCES organizations (id), submitted_by_team uuid REFERENCES teams (id),
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','pending_review','rejected')),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE UNIQUE INDEX guardrail_configs_name ON guardrail_configs (owner_org, name) NULLS NOT DISTINCT;
CREATE TABLE guardrail_mounts (
  scope_kind text NOT NULL CHECK (scope_kind IN ('org','team','project','key','model_group','deployment')),
  scope_id uuid NOT NULL, guardrail_id uuid NOT NULL REFERENCES guardrail_configs (id) ON DELETE CASCADE,
  PRIMARY KEY (scope_kind, scope_id, guardrail_id)
);
CREATE TABLE guardrail_results (
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(), request_id uuid NOT NULL, guardrail_id uuid NOT NULL, mode text NOT NULL,
  status text NOT NULL CHECK (status IN ('success','flagged','intervened','failed_open','failed_closed','not_run')),
  duration_ms integer NOT NULL CHECK (duration_ms >= 0), cost numeric NOT NULL DEFAULT 0 CHECK (cost >= 0),
  units jsonb NOT NULL DEFAULT '{}',   -- 厂商计费的单元数，键为单元名
  sources text[] NOT NULL DEFAULT '{}' CHECK (sources <@ ARRAY['default_on','enforced','org','team','project','key','model_group','deployment','request','policy']::text[]),   -- 该成员被挂载的来源（H-T39b-1），不进 UsageEvent
  org_id uuid NOT NULL, team_id uuid,
  PRIMARY KEY (created_at, request_id, guardrail_id, mode)
) PARTITION BY RANGE (created_at);
-- 按月分区由 partition_maintenance 预建，整个已结束的分区按 [guardrails] results_retention_days 丢弃（H-T43-2 方案 B）；guardrail_rollups 永久保留
CREATE TABLE guardrail_results_default PARTITION OF guardrail_results DEFAULT;
CREATE INDEX guardrail_results_request ON guardrail_results (request_id);
CREATE TABLE guardrail_rollups (
  day date NOT NULL, subject_kind text NOT NULL, subject_id uuid NOT NULL, org_id uuid NOT NULL, team_id uuid NOT NULL,
  decision text NOT NULL, count bigint NOT NULL DEFAULT 0 CHECK (count >= 0), duration_ms_sum bigint NOT NULL DEFAULT 0,
  score_sum double precision NOT NULL DEFAULT 0,
  PRIMARY KEY (day, subject_kind, subject_id, org_id, team_id, decision)
);
CREATE TABLE content_filter_lists (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), kind text NOT NULL, name text NOT NULL,
  content bytea NOT NULL, sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$')
);

-- 告警（§8.22.1、§8.22.3）
CREATE TABLE alert_channels (
  id uuid PRIMARY KEY, kind text NOT NULL, owner_org uuid REFERENCES organizations (id), config jsonb NOT NULL DEFAULT '{}',
  credential_id uuid REFERENCES credentials (id), status text NOT NULL DEFAULT 'active'
);
CREATE TABLE alert_routes (
  id uuid PRIMARY KEY, alert_type text NOT NULL, scope_type text NOT NULL CHECK (scope_type IN ('global','org','team')), scope_id uuid,
  min_level text NOT NULL, channel_id uuid NOT NULL REFERENCES alert_channels (id) ON DELETE CASCADE, filter_cel text,
  digest_interval_s integer CHECK (digest_interval_s > 0), enabled boolean NOT NULL DEFAULT true,
  CHECK ((scope_type = 'global') = (scope_id IS NULL))
);
CREATE TABLE alert_state (
  alert_type text NOT NULL, dedup_key text NOT NULL, first_sent_at timestamptz NOT NULL, last_sent_at timestamptz NOT NULL,
  count bigint NOT NULL DEFAULT 1 CHECK (count >= 1),
  PRIMARY KEY (alert_type, dedup_key)
);
CREATE TABLE alert_silences (
  id uuid PRIMARY KEY, matcher jsonb NOT NULL, starts_at timestamptz NOT NULL, ends_at timestamptz NOT NULL,
  created_by text NOT NULL, reason text,
  CHECK (ends_at > starts_at)
);
CREATE TABLE alert_deliveries (
  id uuid PRIMARY KEY, alert_type text NOT NULL, dedup_key text NOT NULL, channel_id uuid NOT NULL,
  recipient_sha256 text CHECK (recipient_sha256 ~ '^[0-9a-f]{64}$'), template text, result text NOT NULL,
  attempted_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE alert_detector_state (
  detector text PRIMARY KEY, high_water jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);
-- P8 Task 69：检测器的阈值设置，org_id 为空是平台默认；组织只能设置自己的预算类阈值（§8.22.6）
CREATE TABLE alert_detector_settings (
  detector text NOT NULL, org_id uuid REFERENCES organizations (id), settings jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX alert_detector_settings_key ON alert_detector_settings (detector, org_id) NULLS NOT DISTINCT;
CREATE TABLE email_event_settings (
  org_id uuid REFERENCES organizations (id), event text NOT NULL, enabled boolean NOT NULL DEFAULT true, template text
);
CREATE UNIQUE INDEX email_event_settings_key ON email_event_settings (org_id, event) NULLS NOT DISTINCT;
CREATE TABLE alert_recipients (
  scope_kind text NOT NULL CHECK (scope_kind IN ('key','project','team','membership','org','end_user','tag','model_group',
    'agent_session','mcp_server','shadow_eval_job')),
  scope_id text NOT NULL, email text NOT NULL CHECK (email <> ''),
  PRIMARY KEY (scope_kind, scope_id, email)
);
CREATE TABLE spend_capture_checks (
  day date NOT NULL, provider text NOT NULL, captured numeric NOT NULL, billed numeric NOT NULL, ratio numeric,
  PRIMARY KEY (day, provider)
);

CREATE TABLE idempotency_keys (
  principal_id text NOT NULL, key text NOT NULL CHECK (length(key) BETWEEN 1 AND 255),
  request_sha256 text NOT NULL CHECK (request_sha256 ~ '^[0-9a-f]{64}$'), completed boolean NOT NULL DEFAULT false,
  resource_id text, response jsonb, created_at timestamptz NOT NULL DEFAULT clock_timestamp(), expires_at timestamptz NOT NULL,
  PRIMARY KEY (principal_id, key)
);
CREATE INDEX idempotency_keys_expiry ON idempotency_keys (expires_at);

-- 分区函数（P1 D22、P2 D23）：分区名与边界是计算值，只在此处以 format() 生成 DDL。
-- 范围以 UTC 计：函数级 SET TimeZone（及 DateStyle，drop 函数解析 pg_get_expr 文本）只在函数执行期间生效，返回时恢复调用方的设置。
-- 两个函数开头按 parent 取事务级 advisory 锁，并发调用者串行化（后到者看到已提交的分区）。
-- 分区名 <parent>_pYYYYMM（month）/ <parent>_pYYYYMMDD（day）；分区键为 date 时边界取 date，为 timestamptz 时取 timestamptz。
CREATE FUNCTION litellm_ensure_partitions(parent regclass, granularity text, ahead integer) RETURNS integer
LANGUAGE plpgsql SET TimeZone = 'UTC' SET DateStyle = 'ISO' AS $$
DECLARE
  key_type regtype;
  parent_schema name;
  parent_name name;
  step interval;
  start_at timestamptz;
  lo timestamptz;
  hi timestamptz;
  part_name text;
  created integer := 0;
BEGIN
  PERFORM pg_advisory_xact_lock(parent::oid::bigint);
  IF granularity IS NULL OR granularity NOT IN ('month', 'day') THEN
    RAISE EXCEPTION 'unknown partition granularity %', granularity;
  END IF;
  IF ahead IS NULL OR ahead < 0 THEN
    RAISE EXCEPTION 'partitions ahead must be non-negative, got %', ahead;
  END IF;
  SELECT a.atttypid::regtype INTO key_type
    FROM pg_partitioned_table pt
    JOIN pg_attribute a ON a.attrelid = pt.partrelid AND a.attnum = pt.partattrs[0]
   WHERE pt.partrelid = parent AND pt.partstrat = 'r' AND pt.partnatts = 1;
  IF key_type IS NULL OR key_type NOT IN ('date'::regtype, 'timestamptz'::regtype) THEN
    RAISE EXCEPTION '% is not range-partitioned on one date or timestamptz column', parent;
  END IF;
  SELECT ns.nspname, c.relname INTO parent_schema, parent_name
    FROM pg_class c JOIN pg_namespace ns ON ns.oid = c.relnamespace
   WHERE c.oid = parent;
  step := ('1 ' || granularity)::interval;
  start_at := date_trunc(granularity, now());
  FOR step_no IN 0..ahead LOOP
    lo := start_at + step_no * step;
    hi := lo + step;
    part_name := parent_name || '_p' || to_char(lo, CASE granularity WHEN 'month' THEN 'YYYYMM' ELSE 'YYYYMMDD' END);
    CONTINUE WHEN EXISTS (
      SELECT 1 FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
       WHERE inh.inhparent = parent AND c.relname = part_name);
    IF key_type = 'date'::regtype THEN
      EXECUTE format('CREATE TABLE %I.%I PARTITION OF %s FOR VALUES FROM (%L) TO (%L)',
                     parent_schema, part_name, parent, lo::date, hi::date);
    ELSE
      EXECUTE format('CREATE TABLE %I.%I PARTITION OF %s FOR VALUES FROM (%L) TO (%L)',
                     parent_schema, part_name, parent, lo, hi);
    END IF;
    created := created + 1;
  END LOOP;
  RETURN created;
END
$$;
-- 只处理名称匹配 <parent>_pYYYYMM / <parent>_pYYYYMMDD 且上界 ≤ cutoff 的分区（DETACH + DROP）；从不触及 DEFAULT 分区
CREATE FUNCTION litellm_drop_partitions_before(parent regclass, cutoff timestamptz) RETURNS integer
LANGUAGE plpgsql SET TimeZone = 'UTC' SET DateStyle = 'ISO' AS $$
DECLARE
  prefix text;
  part record;
  upper_bound timestamptz;
  dropped integer := 0;
BEGIN
  PERFORM pg_advisory_xact_lock(parent::oid::bigint);
  IF cutoff IS NULL THEN
    RAISE EXCEPTION 'cutoff must not be null';
  END IF;
  SELECT c.relname || '_p' INTO prefix FROM pg_class c WHERE c.oid = parent;
  FOR part IN
    SELECT ns.nspname AS schema_name, c.relname AS table_name, pg_get_expr(c.relpartbound, c.oid) AS bound
      FROM pg_inherits inh
      JOIN pg_class c ON c.oid = inh.inhrelid
      JOIN pg_namespace ns ON ns.oid = c.relnamespace
     WHERE inh.inhparent = parent
       AND left(c.relname, length(prefix)) = prefix
       AND substr(c.relname, length(prefix) + 1) ~ '^([0-9]{6}|[0-9]{8})$'
     ORDER BY c.relname
  LOOP
    CONTINUE WHEN part.bound = 'DEFAULT';
    upper_bound := substring(part.bound FROM 'TO \(''([^'']+)''\)$')::timestamptz;
    IF upper_bound IS NULL THEN
      RAISE EXCEPTION 'partition % has no readable upper bound: %', part.table_name, part.bound;
    END IF;
    CONTINUE WHEN upper_bound > cutoff;
    EXECUTE format('ALTER TABLE %s DETACH PARTITION %I.%I', parent, part.schema_name, part.table_name);
    EXECUTE format('DROP TABLE %I.%I', part.schema_name, part.table_name);
    dropped := dropped + 1;
  END LOOP;
  RETURN dropped;
END
$$;

-- 授权（§8.17；P6）
CREATE TABLE deployment_identity (id smallint PRIMARY KEY CHECK (id = 1), install_id uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
INSERT INTO deployment_identity (id, install_id) VALUES (1, gen_random_uuid());
CREATE TABLE licenses (
  id uuid PRIMARY KEY, envelope bytea NOT NULL, envelope_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(envelope_sha256) = 32),
  key_id text NOT NULL, licensee_name text NOT NULL, issued_at timestamptz NOT NULL, not_before timestamptz NOT NULL,
  expires_at timestamptz NOT NULL, features text[] NOT NULL, imported_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  imported_by text NOT NULL, removed_at timestamptz, removed_by text
);  -- 展示列只用于查询；每个实例自行从 envelope 验签（§8.17.6）
CREATE TABLE license_revocations (
  id smallint PRIMARY KEY CHECK (id = 1), envelope bytea NOT NULL, srl_id text NOT NULL,
  sequence bigint NOT NULL CHECK (sequence >= 0), issued_at timestamptz NOT NULL, imported_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE license_clock (id smallint PRIMARY KEY CHECK (id = 1), high_water_at timestamptz NOT NULL, rollback_detected_at timestamptz);
INSERT INTO license_clock (id, high_water_at) VALUES (1, now());
CREATE TABLE license_state (
  id smallint PRIMARY KEY CHECK (id = 1),
  state text NOT NULL CHECK (state IN ('community','pending','valid','expiring','grace','over_limit_grace','lapsed')),
  effective_license_id uuid, t_eval timestamptz, over_limit_since timestamptz, updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO license_state (id, state) VALUES (1, 'community');
CREATE TABLE license_usage (name text PRIMARY KEY CHECK (name ~ '^(users|orgs|teams|idp_users|auto_router:[a-z0-9_]+)$'), value bigint NOT NULL DEFAULT 0 CHECK (value >= 0));
INSERT INTO license_usage (name) VALUES ('users'), ('orgs'), ('teams'), ('idp_users');

-- 身份（§8.21、§8.23.23；P6）
CREATE TABLE identity_providers (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL,
  kind text NOT NULL CHECK (kind IN ('oidc','saml','scim','jwt','oauth2_introspection','oauth2_proxy','custom_auth_webhook','custom_sso_webhook')),
  enabled boolean NOT NULL DEFAULT true, mode text NOT NULL DEFAULT 'active' CHECK (mode IN ('active','shadow')),
  config jsonb NOT NULL, credential_id uuid REFERENCES credentials (id), aux_credential_id uuid REFERENCES credentials (id),   -- D34
  max_role text NOT NULL CHECK (max_role IN ('platform_admin','platform_viewer','org_admin','team_admin','project_admin','member','viewer')),
  role_sync text NOT NULL DEFAULT 'sync' CHECK (role_sync IN ('sync','jit_only')), jit_enabled boolean NOT NULL DEFAULT false,
  jwt_issuer text, jwt_audience text, created_by_user_id uuid REFERENCES users (id), created_by_role text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  jwks_refreshed_at timestamptz,   -- 管理员强制刷新 JWKS 的时刻（跨实例）：早于它取回的副本不再使用
  CHECK (owner_org IS NULL OR kind IN ('oidc','saml','scim','jwt')),
  CHECK (owner_org IS NULL OR max_role IN ('org_admin','team_admin','project_admin','member','viewer')),
  CHECK ((kind = 'jwt') = (jwt_issuer IS NOT NULL AND jwt_audience IS NOT NULL))
);
CREATE UNIQUE INDEX identity_providers_owner_name ON identity_providers (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX identity_providers_jwt_iss_aud ON identity_providers (jwt_issuer, jwt_audience) WHERE kind = 'jwt' AND enabled AND deleted_at IS NULL;
-- users ↔ identity_providers 互相引用，四个 provider 列的外键只能在此补加
ALTER TABLE users ADD FOREIGN KEY (managed_by_provider_id) REFERENCES identity_providers (id);
ALTER TABLE users ADD FOREIGN KEY (platform_role_granted_by_provider_id) REFERENCES identity_providers (id);
ALTER TABLE teams ADD FOREIGN KEY (managed_by_provider_id) REFERENCES identity_providers (id);
ALTER TABLE memberships ADD FOREIGN KEY (granted_by_provider_id) REFERENCES identity_providers (id);
CREATE TABLE idp_role_mappings (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id),
  match_kind text NOT NULL CHECK (match_kind IN ('group','claim_value','scim_group')), match_claim text, match_value text NOT NULL,
  target_platform_role text CHECK (target_platform_role IN ('platform_admin','platform_viewer')),
  target_org_id uuid REFERENCES organizations (id), target_team_id uuid REFERENCES teams (id),
  target_role text CHECK (target_role IN ('org_admin','team_admin','member','viewer')),
  confirm_platform_role boolean NOT NULL DEFAULT false, created_by_user_id uuid REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(target_platform_role, target_org_id, target_team_id) = 1),
  CHECK ((target_platform_role IS NULL) = (target_role IS NOT NULL)),
  CHECK ((match_kind = 'claim_value') = (match_claim IS NOT NULL)),
  CHECK (target_platform_role IS NULL OR confirm_platform_role)
);
CREATE INDEX idp_role_mappings_provider ON idp_role_mappings (provider_id);
CREATE TABLE user_identities (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), provider_id uuid NOT NULL REFERENCES identity_providers (id),
  subject text NOT NULL, channel text NOT NULL CHECK (channel IN ('platform_oidc','org_idp','saml','scim','jwt','custom_sso','agent_enrollment')),
  linked_at timestamptz NOT NULL DEFAULT now(), linked_by text NOT NULL, last_login_at timestamptz,
  UNIQUE (provider_id, subject)
);
CREATE INDEX user_identities_user ON user_identities (user_id);
CREATE TABLE org_email_domains (
  id uuid PRIMARY KEY, domain text NOT NULL CHECK (domain = lower(domain) AND domain ~ '^[a-z0-9.-]+\.[a-z]{2,}$'),
  org_id uuid NOT NULL REFERENCES organizations (id), status text NOT NULL CHECK (status IN ('pending','verified','revoked')),
  challenge_token text NOT NULL, requested_by_user_id uuid REFERENCES users (id), verified_at timestamptz, verified_by text,
  last_checked_at timestamptz, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX org_email_domains_live ON org_email_domains (domain) WHERE status <> 'revoked';   -- 全局只能被一个组织认领
CREATE TABLE scim_tokens (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id),
  token_hash bytea NOT NULL UNIQUE CHECK (octet_length(token_hash) = 32), token_prefix text NOT NULL CHECK (token_prefix ~ '^[0-9A-Za-z]{8}$'),
  expires_at timestamptz NOT NULL, allowed_cidrs cidr[], revoked_at timestamptz, last_used_at timestamptz,
  created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE scim_external_ids (
  provider_id uuid NOT NULL REFERENCES identity_providers (id), resource_type text NOT NULL CHECK (resource_type IN ('User','Group')),
  external_id text NOT NULL, resource_id uuid NOT NULL, PRIMARY KEY (provider_id, resource_type, external_id)
);
CREATE TABLE scim_groups (                                                  -- D43
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id), display_name text NOT NULL,
  team_id uuid REFERENCES teams (id), created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE TABLE scim_group_members (group_id uuid NOT NULL REFERENCES scim_groups (id), user_id uuid NOT NULL REFERENCES users (id), PRIMARY KEY (group_id, user_id));
CREATE TABLE scim_group_links (
  provider_id uuid NOT NULL REFERENCES identity_providers (id), external_group text NOT NULL, team_id uuid NOT NULL REFERENCES teams (id),
  created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (provider_id, external_group)
);
CREATE TABLE scim_change_guard (                                            -- D42
  provider_id uuid PRIMARY KEY REFERENCES identity_providers (id), buckets jsonb NOT NULL DEFAULT '{}',
  threshold_min integer NOT NULL DEFAULT 50 CHECK (threshold_min >= 1), threshold_pct numeric NOT NULL DEFAULT 0.10 CHECK (threshold_pct > 0 AND threshold_pct <= 1),
  window_s integer NOT NULL DEFAULT 900 CHECK (window_s BETWEEN 60 AND 86400), tripped_at timestamptz, approved_until timestamptz
);
CREATE TABLE jwt_key_mappings (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id), claim_name text NOT NULL, claim_value text NOT NULL,
  key_id uuid NOT NULL REFERENCES api_keys (id), created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), UNIQUE (provider_id, claim_name, claim_value)
);
CREATE TABLE platform_settings (id smallint PRIMARY KEY CHECK (id = 1), auth jsonb NOT NULL DEFAULT '{}', version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_at timestamptz NOT NULL DEFAULT now());
INSERT INTO platform_settings (id) VALUES (1);
CREATE TABLE invitations (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid REFERENCES teams (id),
  email text NOT NULL CHECK (email = lower(email)),   -- P6 Task 27：邀请只带被邀请邮箱，不预建用户
  role text NOT NULL CHECK (role IN ('org_admin','team_admin','member','viewer')), token_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(token_sha256) = 32),
  expires_at timestamptz NOT NULL, accepted_at timestamptz, revoked_at timestamptz, created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id), CHECK ((role = 'org_admin') = (team_id IS NULL))
);
CREATE INDEX invitations_pending_email ON invitations (email) WHERE accepted_at IS NULL AND revoked_at IS NULL;   -- P6 Task 20：SSO 登录按邮箱查 pending 邀请

-- Responses 状态存储（§8.15、§8.18.4.1；P4）。已删除与已过期由 deleted_at、expires_at 表达，不是 status 取值
CREATE TABLE responses (
  id text PRIMARY KEY CHECK (id <> ''),
  team_id uuid NOT NULL REFERENCES teams (id),
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id),   -- 创建时从 api_keys 复制，key 轮换后沿谱系不变
  key_id uuid NOT NULL REFERENCES api_keys (id),
  model_group_id uuid NOT NULL REFERENCES model_groups (id),
  origin_deployment_id uuid REFERENCES deployments (id),   -- queued 的 background 行尚未选定 deployment
  previous_response_id text,                                -- 不建外键：父行可先于子行被清理，子行靠自身 input_snapshot 续接
  depth integer NOT NULL DEFAULT 0 CHECK (depth >= 0),
  protocol text NOT NULL CHECK (protocol IN ('responses','interactions')),
  background boolean NOT NULL DEFAULT false,
  status text NOT NULL CHECK (status IN ('queued','in_progress','completed','failed','incomplete','cancelled')),
  cancel_requested_at timestamptz,
  input_snapshot jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(input_snapshot) = 'array'),   -- item 内容 hash 的有序列表
  output_items jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(output_items) = 'array'),
  response_envelope bytea,                                  -- team DEK 加密；queued 行尚无封装
  usage jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), expires_at timestamptz NOT NULL, deleted_at timestamptz,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1),
  CHECK (background OR status IN ('completed','failed','incomplete')),
  CHECK (cancel_requested_at IS NULL OR background)
);
CREATE INDEX responses_expires_at ON responses (expires_at);
CREATE TABLE response_items (
  team_id uuid NOT NULL REFERENCES teams (id), content_hash bytea NOT NULL CHECK (octet_length(content_hash) = 32),
  body_enc bytea NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (team_id, content_hash)
);
CREATE INDEX response_items_created_at ON response_items (created_at);
CREATE TABLE response_events (
  response_id text NOT NULL REFERENCES responses (id) ON DELETE CASCADE, seq bigint NOT NULL CHECK (seq >= 0),
  event_type text NOT NULL, payload_enc bytea NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (response_id, seq)
);
CREATE TABLE provider_conversations (
  conversation_id text PRIMARY KEY CHECK (conversation_id <> ''), team_id uuid NOT NULL REFERENCES teams (id),
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id),
  credential_id uuid NOT NULL REFERENCES credentials (id), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1)
);

-- 托管资源（§8.18.7.1）：id 为 <kind前缀>-lgw_<ULID>；internal_id 供账本的 resource_id uuid 与资源预算维度使用，对外只暴露 id
CREATE TABLE managed_resources (
  id text PRIMARY KEY CHECK (id <> ''), internal_id uuid NOT NULL UNIQUE,
  kind text NOT NULL CHECK (kind ~ '^[a-z][a-z0-9_]*$'),
  parent_id text REFERENCES managed_resources (id),
  team_id uuid NOT NULL REFERENCES teams (id),
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id),
  key_id uuid NOT NULL REFERENCES api_keys (id),
  state text NOT NULL CHECK (state IN ('creating','active','deleting','deleted','orphaned')),
  placement uuid[] NOT NULL DEFAULT '{}',                   -- 目标模型组集合
  min_bindings integer NOT NULL DEFAULT 1 CHECK (min_bindings >= 1), min_bindings_any boolean NOT NULL DEFAULT false,
  purpose text, metadata jsonb NOT NULL DEFAULT '{}', bytes bigint CHECK (bytes >= 0),
  created_at timestamptz NOT NULL DEFAULT now(), expires_at timestamptz, deleted_at timestamptz,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE (id, internal_id),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1)
);
CREATE INDEX managed_resources_parent ON managed_resources (parent_id) WHERE parent_id IS NOT NULL;
CREATE UNIQUE INDEX managed_resources_vector_store_file ON managed_resources (parent_id, (metadata ->> 'file_id')) WHERE kind = 'vector_store_file' AND state IN ('creating','active');
CREATE INDEX managed_resources_reconcile ON managed_resources (state, created_at) WHERE state IN ('creating','deleting','orphaned');
CREATE INDEX managed_resources_expiry ON managed_resources (expires_at) WHERE state = 'active' AND expires_at IS NOT NULL;
CREATE TABLE managed_resource_bindings (
  resource_id text NOT NULL REFERENCES managed_resources (id), deployment_id uuid NOT NULL REFERENCES deployments (id),
  provider_resource_id_enc bytea NOT NULL,                  -- team DEK 加密
  state text NOT NULL CHECK (state IN ('creating','active','deleting','deleted','failed')),
  attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0), last_error text, updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (resource_id, deployment_id)
);
CREATE INDEX managed_resource_bindings_deployment ON managed_resource_bindings (deployment_id);
-- [用户裁定 2026-12-06：ruling 80] 丢失的 provider 副本（§8.18.10）：FileCopier 的副本删除（discard）失败时记下的墓碑，
-- 由补偿任务按退避重试删除；provider 对象 id 以资源所属 team 的 DEK 加密（AAD `<resource>:<deployment>:lost-copy`），
-- owner_org 是凭证所有者（deployment 的组织，全局 deployment 为 NULL）；pending 的行阻止该 team 的 DEK shred 与该组织的凭证 shred
CREATE TABLE lost_provider_copies (
  id uuid PRIMARY KEY, resource_id text NOT NULL REFERENCES managed_resources (id), kind text NOT NULL CHECK (kind <> ''),
  team_id uuid NOT NULL REFERENCES teams (id), owner_org uuid REFERENCES organizations (id),
  deployment_id uuid NOT NULL REFERENCES deployments (id), provider text NOT NULL CHECK (provider <> ''),
  provider_object_enc bytea NOT NULL,
  state text NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','deleted','exhausted')),
  attempts integer NOT NULL DEFAULT 1 CHECK (attempts >= 0), next_attempt_at timestamptz NOT NULL, last_error text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX lost_provider_copies_due ON lost_provider_copies (next_attempt_at) WHERE state = 'pending';
CREATE INDEX lost_provider_copies_team ON lost_provider_copies (team_id) WHERE state = 'pending';
CREATE INDEX lost_provider_copies_org ON lost_provider_copies (owner_org) WHERE state = 'pending';
CREATE INDEX lost_provider_copies_deployment ON lost_provider_copies (deployment_id) WHERE state = 'pending';

-- 异步作业（§8.18.6.1）：job_id 同时是托管资源 id；internal_id 与该资源一致，是 billing_operations.async_job_id 的逻辑引用（不建外键，同 parent_operation_id）
CREATE TABLE async_jobs (
  job_id text PRIMARY KEY, internal_id uuid NOT NULL UNIQUE,
  kind text NOT NULL CHECK (kind ~ '^[a-z][a-z0-9_]*$'),
  operation_id uuid NOT NULL UNIQUE,                        -- 逻辑引用：operation 归档后行不再在 billing_operations
  team_id uuid NOT NULL REFERENCES teams (id),
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id),
  deployment_id uuid NOT NULL REFERENCES deployments (id),
  provider_job_ref bytea,                                   -- team DEK 加密；提交被拒的作业没有
  state text NOT NULL CHECK (state IN ('submitting','running','awaiting_input','cancelling','finalizing','finished','failed_to_submit','timed_out','lost')),
  provider_status text,
  next_poll_at timestamptz, poll_owner uuid, poll_generation bigint NOT NULL DEFAULT 0 CHECK (poll_generation >= 0), poll_lease_until timestamptz,
  deadline_at timestamptz NOT NULL, cancel_requested_at timestamptz, last_error text,
  created_at timestamptz NOT NULL DEFAULT now(), finalized_at timestamptz,
  state_changed_at timestamptz NOT NULL DEFAULT now(),               -- 每次 state 变化时更新（插入时与 created_at 同值）；P12 G5 async-minute-buckets 按它分桶（用户裁定 2026-12-04）
  FOREIGN KEY (job_id, internal_id) REFERENCES managed_resources (id, internal_id),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1),
  CHECK (provider_job_ref IS NOT NULL OR state IN ('submitting','failed_to_submit'))
);
CREATE INDEX async_jobs_next_poll ON async_jobs (next_poll_at) WHERE state IN ('running','awaiting_input','cancelling','finalizing','timed_out');
CREATE TABLE enqueued_token_reservations (
  operation_id uuid NOT NULL, scope_kind text NOT NULL CHECK (scope_kind IN ('key','team')), scope_id text NOT NULL,
  tokens bigint NOT NULL CHECK (tokens >= 0), created_at timestamptz NOT NULL DEFAULT now(), released_at timestamptz,
  PRIMARY KEY (operation_id, scope_kind, scope_id)
);
CREATE INDEX enqueued_token_reservations_open ON enqueued_token_reservations (scope_kind, scope_id) WHERE released_at IS NULL;
-- batch 硬预算的数量上界（§8.18.6.4）：存数量不存金额
CREATE TABLE batch_input_bounds (
  file_id text NOT NULL REFERENCES managed_resources (id), endpoint text NOT NULL, model_group_id uuid NOT NULL REFERENCES model_groups (id),
  line_count bigint NOT NULL CHECK (line_count >= 0), input_token_bound bigint NOT NULL CHECK (input_token_bound >= 0),
  output_token_bound bigint NOT NULL CHECK (output_token_bound >= 0), image_units_bound bigint NOT NULL DEFAULT 0 CHECK (image_units_bound >= 0),
  computed_with text NOT NULL,
  PRIMARY KEY (file_id, endpoint, model_group_id)
);
-- 上游把 batch 请求内联（anthropic）时网关自己保存的输入行（§8.18.6.4，E-P5T23-1）：团队 DEK 加密，文件进入 deleting 时删除
CREATE TABLE batch_input_lines (
  file_id text PRIMARY KEY REFERENCES managed_resources (id), lines_enc bytea NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);

-- 配置定义的透传端点（§8.18.9）。org_id 为 NULL 表示全局端点。
-- cost_per_request NOT NULL 且无默认值（ruling 107、113）：未写价格的行无法存入，免费端点显式写 0
CREATE TABLE passthrough_endpoints (
  id uuid PRIMARY KEY, org_id uuid REFERENCES organizations (id),
  path text NOT NULL CHECK (path ~ '^/[^\s]*$'), target text NOT NULL CHECK (target <> ''),
  inject_credential_id uuid REFERENCES credentials (id),
  auth text NOT NULL DEFAULT 'required' CHECK (auth IN ('required','none')),
  cost_per_request numeric NOT NULL CHECK (cost_per_request >= 0), max_cost_per_request numeric CHECK (max_cost_per_request >= 0),
  usage_parser jsonb, body_limit_bytes bigint CHECK (body_limit_bytes > 0), allow_streaming boolean NOT NULL DEFAULT false,
  methods text[] NOT NULL DEFAULT '{GET,POST,PUT,DELETE,PATCH}' CHECK (cardinality(methods) >= 1 AND methods <@ ARRAY['GET','POST','PUT','DELETE','PATCH','HEAD','OPTIONS']::text[]),
  include_subpath boolean NOT NULL DEFAULT false, allowed_headers text[] NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK (auth <> 'none' OR (org_id IS NULL AND inject_credential_id IS NULL))   -- auth=none 只限全局端点且不注入凭证
);
CREATE UNIQUE INDEX passthrough_endpoints_path_live ON passthrough_endpoints (org_id, path) NULLS NOT DISTINCT WHERE deleted_at IS NULL;

-- virtual key 明文的外部 secret manager 存储（P8 Task 71，§16.1 #7）。目标由 platform_admin 配置，凭证是 integration_secret 凭证（只属平台）；
-- settings 只经 domain BackendSettings 读写，path_template 只经 domain PathTemplate 读写；网关不读回
CREATE TABLE key_storage_targets (
  id uuid PRIMARY KEY, name text NOT NULL CHECK (name <> ''),
  backend text NOT NULL CHECK (backend IN ('vault','aws_sm','azure_kv','gcp_sm')),
  settings jsonb NOT NULL, endpoint text NOT NULL CHECK (endpoint ~ '^https://[^\s]+$'),
  credential_id uuid NOT NULL REFERENCES credentials (id), path_template text NOT NULL CHECK (path_template <> ''),
  enabled boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK (settings ->> 'backend' = backend)
);
CREATE UNIQUE INDEX key_storage_targets_name ON key_storage_targets (name);
-- 组织逐个开启：一个组织至多一个目标，没有行就是没有开启
CREATE TABLE key_storage_orgs (
  org_id uuid PRIMARY KEY REFERENCES organizations (id), target_id uuid NOT NULL REFERENCES key_storage_targets (id),
  enabled_by text NOT NULL, enabled_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX key_storage_orgs_target ON key_storage_orgs (target_id);
-- MCP 与 OAuth 授权服务器（§8.10；P7）
CREATE TABLE mcp_server_health (
  server_id uuid PRIMARY KEY REFERENCES mcp_servers (id) ON DELETE CASCADE,
  status text NOT NULL CHECK (status IN ('healthy','reachable','unhealthy','unknown')), checked_at timestamptz NOT NULL,
  error_class text CHECK (error_class IN ('timeout','unreachable','upstream_error','auth_required','internal')), checked_by_instance text
);
CREATE TABLE mcp_pinned_catalogs (
  server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, tool_name text NOT NULL, description text, input_schema jsonb NOT NULL,
  pinned_by_user_id uuid REFERENCES users (id), pinned_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (server_id, tool_name)
);
CREATE TABLE mcp_tools (
  id uuid PRIMARY KEY, server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, tool_name text NOT NULL,
  first_seen_at timestamptz NOT NULL DEFAULT now(), last_seen_at timestamptz NOT NULL DEFAULT now(), last_description_hash text,
  UNIQUE (server_id, tool_name)
);
CREATE TABLE mcp_toolset_tools (
  toolset_id uuid NOT NULL REFERENCES mcp_toolsets (id) ON DELETE CASCADE, server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE,
  tool_name text NOT NULL, PRIMARY KEY (toolset_id, server_id, tool_name)
);
CREATE TABLE mcp_permissions (
  id uuid PRIMARY KEY,
  subject_kind text NOT NULL CHECK (subject_kind IN ('org','team','project','key','user','end_user','agent')), subject_id uuid NOT NULL,
  servers uuid[] NOT NULL DEFAULT '{}', access_groups uuid[] NOT NULL DEFAULT '{}', toolsets uuid[] NOT NULL DEFAULT '{}',
  tool_allow jsonb NOT NULL DEFAULT '{}', tool_block jsonb NOT NULL DEFAULT '[]', tool_search_enabled boolean,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (subject_kind, subject_id)
);
-- 全局一行加每组织覆盖一行；设计 §8.11.8 的单表 settings 属 P10，P10 可并入
CREATE TABLE mcp_settings (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), value jsonb NOT NULL DEFAULT '{}',
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE NULLS NOT DISTINCT (owner_org)
);
-- client_secret 与 registration_access_token 封装在 credentials 行（kind oauth_client_credentials），沿用信封加密与 KEK 重包
CREATE TABLE mcp_oauth_clients (
  id uuid PRIMARY KEY, server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, issuer text NOT NULL, client_id text NOT NULL,
  credential_id uuid REFERENCES credentials (id), redirect_uris text[] NOT NULL DEFAULT '{}', expires_at timestamptz,
  -- 注册时上游返回的 token_endpoint_auth_method；机密 client 才有 credential_id（secret 只在凭证存储里）
  -- 用户裁定 2026-12-04（32）：client_credentials 的 private_key_jwt 与 none 从 server 关联的这一行取 client_id；private_key_jwt 的私钥是本行的 oauth_private_key 凭证，none 没有凭证
  token_endpoint_auth_method text NOT NULL DEFAULT 'client_secret_basic' CHECK (token_endpoint_auth_method IN ('none','client_secret_basic','client_secret_post','private_key_jwt')),
  CHECK (token_endpoint_auth_method <> 'private_key_jwt' OR credential_id IS NOT NULL),
  CHECK (token_endpoint_auth_method <> 'none' OR credential_id IS NULL),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (server_id, issuer)
);
ALTER TABLE mcp_servers ADD CONSTRAINT mcp_servers_oauth_client_fk FOREIGN KEY (oauth_client_id) REFERENCES mcp_oauth_clients (id);
CREATE TABLE org_deks (
  org_id uuid PRIMARY KEY REFERENCES organizations (id), wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE INDEX org_deks_kek ON org_deks (kek_id);
-- 每行 DEK 加密明文得 ciphertext，该行 DEK 被 org DEK 包裹得 dek_wrapped；AAD 绑定 (user_id, server_id, kind, version)
CREATE TABLE mcp_user_credentials (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), org_id uuid NOT NULL REFERENCES organizations (id),
  server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, kind text NOT NULL CHECK (kind IN ('api_key','oauth')),
  ciphertext bytea NOT NULL, dek_wrapped bytea NOT NULL, expires_at timestamptz, scopes text[] NOT NULL DEFAULT '{}',
  issuer text, subject text, binding_proof bytea,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (user_id, server_id, kind)
);
CREATE INDEX mcp_user_credentials_org ON mcp_user_credentials (org_id);
CREATE TABLE mcp_user_variables (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), org_id uuid NOT NULL REFERENCES organizations (id),
  server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, ciphertext bytea NOT NULL, dek_wrapped bytea NOT NULL,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (user_id, server_id)
);
CREATE INDEX mcp_user_variables_org ON mcp_user_variables (org_id);
CREATE TABLE mcp_sso_assertions (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), org_id uuid NOT NULL REFERENCES organizations (id),
  idp_id uuid NOT NULL REFERENCES identity_providers (id), ciphertext bytea NOT NULL, dek_wrapped bytea NOT NULL,
  expires_at timestamptz NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (user_id, idp_id)
);
CREATE INDEX mcp_sso_assertions_org ON mcp_sso_assertions (org_id);
CREATE INDEX mcp_sso_assertions_expiry ON mcp_sso_assertions (expires_at);
CREATE TABLE mcp_tool_prices (
  server_id uuid NOT NULL REFERENCES mcp_servers (id) ON DELETE CASCADE, tool_name text NOT NULL,
  unit_price numeric NOT NULL CHECK (unit_price >= 0), updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (server_id, tool_name)
);
CREATE TABLE oauth_clients (
  client_id text PRIMARY KEY CHECK (client_id <> ''), redirect_uris text[] NOT NULL CHECK (cardinality(redirect_uris) BETWEEN 1 AND 4),
  client_name text, software_id text, created_at timestamptz NOT NULL DEFAULT now(), last_used_at timestamptz
);
CREATE INDEX oauth_clients_last_used ON oauth_clients (last_used_at);
CREATE TABLE oauth_grants (
  id uuid PRIMARY KEY, family_id uuid NOT NULL, client_id text NOT NULL REFERENCES oauth_clients (client_id),
  user_id uuid NOT NULL REFERENCES users (id), team_id uuid REFERENCES teams (id), kind text NOT NULL CHECK (kind IN ('mcp','cli')),
  api_key_id uuid REFERENCES api_keys (id),   -- the key a jwt_key_mappings row mapped the assertion to: the grant carries that key's limits
  scopes text[] NOT NULL, resource text NOT NULL,
  refresh_token_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(refresh_token_sha256) = 32), replaced_by uuid REFERENCES oauth_grants (id),
  expires_at timestamptz NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), last_used_at timestamptz, revoked_at timestamptz
);
CREATE INDEX oauth_grants_family ON oauth_grants (family_id);
CREATE INDEX oauth_grants_user ON oauth_grants (user_id);
CREATE INDEX oauth_grants_client ON oauth_grants (client_id);
CREATE INDEX oauth_grants_key ON oauth_grants (api_key_id) WHERE api_key_id IS NOT NULL;
CREATE TABLE access_group_members (
  id uuid PRIMARY KEY, access_group_id uuid NOT NULL REFERENCES access_groups (id) ON DELETE CASCADE,
  model_group_id uuid REFERENCES model_groups (id), mcp_server_id uuid REFERENCES mcp_servers (id), agent_id uuid REFERENCES agents (id),
  claude_code_plugin_id uuid REFERENCES claude_code_plugins (id),   -- P9（§8.23.16）：访问组可以包含 Claude Code 插件
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(model_group_id, mcp_server_id, agent_id, claude_code_plugin_id) = 1),
  UNIQUE NULLS NOT DISTINCT (access_group_id, model_group_id, mcp_server_id, agent_id, claude_code_plugin_id)
);
CREATE TABLE tools (
  id uuid PRIMARY KEY, name text NOT NULL, kind text NOT NULL CHECK (kind IN ('mcp','function')),
  mcp_tool_id uuid UNIQUE REFERENCES mcp_tools (id) ON DELETE CASCADE, org_id uuid REFERENCES organizations (id),
  first_seen_at timestamptz NOT NULL DEFAULT now(), last_seen_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((kind = 'mcp') = (mcp_tool_id IS NOT NULL))
);
CREATE UNIQUE INDEX tools_function_name ON tools (org_id, name) NULLS NOT DISTINCT WHERE kind = 'function';
CREATE TABLE tool_policies (
  tool_id uuid PRIMARY KEY REFERENCES tools (id) ON DELETE CASCADE, policy text NOT NULL CHECK (policy IN ('allow','deny','require_approval')),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_by_user_id uuid REFERENCES users (id), updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE tool_policy_overrides (
  id uuid PRIMARY KEY, tool_id uuid NOT NULL REFERENCES tools (id) ON DELETE CASCADE,
  key_id uuid REFERENCES api_keys (id), team_id uuid REFERENCES teams (id), policy text NOT NULL CHECK (policy IN ('allow','deny','require_approval')),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(key_id, team_id) = 1), UNIQUE NULLS NOT DISTINCT (tool_id, key_id, team_id)
);

-- sandbox-runner（§8.10.13；P7）：runner 自有，不引用网关业务表
CREATE SCHEMA sandbox;
CREATE TABLE sandbox.instances (
  id uuid PRIMARY KEY, server_id uuid NOT NULL, org_id uuid, user_id uuid, spec_version integer NOT NULL CHECK (spec_version >= 1),
  isolation_key text NOT NULL, env_fingerprint bytea NOT NULL CHECK (octet_length(env_fingerprint) = 32),
  state text NOT NULL CHECK (state IN ('starting','running','failed','recycling','gone')),
  backend text NOT NULL, backend_ref text, created_at timestamptz NOT NULL DEFAULT now(), last_used_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL, version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE UNIQUE INDEX sandbox_instances_key_live ON sandbox.instances (server_id, spec_version, isolation_key, env_fingerprint) WHERE state <> 'gone';
CREATE TABLE sandbox.leases (
  instance_id uuid PRIMARY KEY REFERENCES sandbox.instances (id) ON DELETE CASCADE, holder text NOT NULL, expires_at timestamptz NOT NULL
);
CREATE VIEW sandbox.instances_view AS
  SELECT id, server_id, org_id, user_id, spec_version, isolation_key, state, backend, created_at, last_used_at, expires_at FROM sandbox.instances;
-- 角色由部署层创建（OD-14）；角色不存在时跳过，测试库共用一个账号
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sandbox_runner') THEN
    GRANT USAGE ON SCHEMA sandbox TO sandbox_runner;
    GRANT SELECT, INSERT, UPDATE, DELETE ON sandbox.instances, sandbox.leases TO sandbox_runner;
    REVOKE ALL ON SCHEMA public FROM sandbox_runner;
    REVOKE ALL ON ALL TABLES IN SCHEMA public FROM sandbox_runner;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'gateway') THEN
    GRANT USAGE ON SCHEMA sandbox TO gateway;
    GRANT SELECT ON sandbox.instances_view TO gateway;
    REVOKE ALL ON sandbox.instances, sandbox.leases FROM gateway;
  END IF;
END
$$;


-- P10 管理面（plan P10 Task 2 的一部分，D18、§8.11.9）：类型化设置与控制台品牌资源。
-- `settings` 的键为 (namespace, owner_org, owner_team)，全局行两者皆空；`owner_team` 非空时 `owner_org` 必非空。
CREATE TABLE settings (
  namespace text NOT NULL CHECK (namespace IN ('pricing', 'routing-defaults', 'request-logging', 'websearch-interception',
    'observability', 'release-check', 'ui-settings', 'hub', 'claude-code-marketplace', 'tenant-defaults.team', 'tenant-defaults.user')),
  owner_org uuid REFERENCES organizations (id), owner_team uuid REFERENCES teams (id),
  value jsonb NOT NULL, version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK (owner_team IS NULL OR owner_org IS NOT NULL),
  UNIQUE NULLS NOT DISTINCT (namespace, owner_org, owner_team)
);
-- 控制台 logo 与 favicon 的唯一存储（SSOT）：`/ui/v1/logo`、`/ui/v1/favicon` 与 `ui-settings` 都读这里，只存位图。
CREATE TABLE ui_assets (
  kind text PRIMARY KEY CHECK (kind IN ('logo', 'favicon')),
  content_type text NOT NULL CHECK (content_type IN ('image/png', 'image/jpeg', 'image/webp', 'image/x-icon')),
  bytes bytea NOT NULL CHECK (octet_length(bytes) BETWEEN 1 AND 524288),
  etag text NOT NULL, updated_by text NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);

-- P10 管理面（plan P10 Task 1）：审计日志只追加（OD-4）。UPDATE、DELETE、TRUNCATE 一律以 42501 失败，INSERT 不受影响。
CREATE INDEX audit_log_target_at ON audit_log (target_kind, target_id, at);
CREATE INDEX audit_log_actor_at ON audit_log (actor_id, at);
CREATE FUNCTION litellm_audit_log_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'audit_log is append-only' USING ERRCODE = '42501';
END
$$;
CREATE TRIGGER audit_log_no_update_delete BEFORE UPDATE OR DELETE ON audit_log
  FOR EACH ROW EXECUTE FUNCTION litellm_audit_log_immutable();
CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
  FOR EACH STATEMENT EXECUTE FUNCTION litellm_audit_log_immutable();

-- 花费导出（§8.11.7）：导出任务与分块结果，块不超过 8 MiB。
CREATE TABLE spend_exports (
  id uuid PRIMARY KEY, org_id uuid REFERENCES organizations (id), requested_by text NOT NULL,
  format text NOT NULL CHECK (format IN ('csv', 'parquet')),
  range_from timestamptz NOT NULL, range_to timestamptz NOT NULL, CHECK (range_to > range_from),
  state text NOT NULL CHECK (state IN ('queued', 'running', 'succeeded', 'failed', 'expired')),
  row_count bigint NOT NULL DEFAULT 0 CHECK (row_count >= 0), byte_count bigint NOT NULL DEFAULT 0 CHECK (byte_count >= 0),
  error_code text, created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz, expires_at timestamptz,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE TABLE spend_export_chunks (
  export_id uuid NOT NULL REFERENCES spend_exports (id) ON DELETE CASCADE, seq integer NOT NULL CHECK (seq >= 0),
  content bytea NOT NULL CHECK (octet_length(content) <= 8388608),
  PRIMARY KEY (export_id, seq)
);

-- 系统告警的忽略与暂停（§8.26.6）：最多 30 天。
CREATE TABLE system_warning_acks (
  warning_id text NOT NULL, scope text NOT NULL, kind text NOT NULL CHECK (kind IN ('ignore', 'snooze')),
  acked_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), until timestamptz NOT NULL,
  PRIMARY KEY (warning_id, scope),
  CHECK (until <= created_at + interval '30 days')
);

-- 成本调整（§8.8）：按 provider 或 model group 的加价与折扣，引用写入时的价格覆盖版本。
CREATE TABLE cost_adjustments (
  id uuid PRIMARY KEY, provider text, model_group_id uuid REFERENCES model_groups (id),
  margin numeric NOT NULL DEFAULT 0 CHECK (margin >= 0),
  discount numeric NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount < 1),
  effective_from timestamptz NOT NULL, effective_to timestamptz CHECK (effective_to IS NULL OR effective_to > effective_from),
  overrides_revision bigint NOT NULL REFERENCES price_override_versions (revision), created_by text NOT NULL,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), created_at timestamptz NOT NULL DEFAULT now(), deleted_at timestamptz,
  CHECK (num_nonnulls(provider, model_group_id) = 1)
);

-- 用户个人 provider 连接（§8.25.1）：密文由 team DEK 加密。
CREATE TABLE user_provider_connections (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), credential_id uuid NOT NULL REFERENCES credentials (id),
  team_id uuid NOT NULL REFERENCES teams (id), ciphertext bytea NOT NULL, dek_id text NOT NULL,
  state text NOT NULL CHECK (state IN ('connected', 'reauth_required')), connected_at timestamptz NOT NULL,
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  UNIQUE (user_id, credential_id)
);

-- P10 请求与错误日志（plan P10 Task 2，设计 §8.26.2）。时间一律 UTC；明细按日分区，正文单独成表。
CREATE TABLE request_logs (
  request_id text NOT NULL, started_at timestamptz NOT NULL, ended_at timestamptz, duration_ms integer CHECK (duration_ms >= 0),
  ttft_ms integer CHECK (ttft_ms >= 0), instance_id uuid,
  surface text NOT NULL CHECK (surface IN ('inference', 'mcp', 'passthrough', 'a2a', 'realtime')),
  route_family text NOT NULL, http_status smallint,
  outcome text NOT NULL CHECK (outcome IN ('success', 'client_cancelled', 'rejected_auth', 'rejected_forbidden', 'rejected_invalid',
    'rejected_rate_limit', 'rejected_budget', 'upstream_error', 'gateway_error', 'unavailable')),
  error_code text, error_message text CHECK (octet_length(error_message) <= 2048), upstream_status smallint,
  key_id uuid, key_prefix text, org_id uuid, team_id uuid, project_id uuid, user_id uuid, service_account_id uuid,
  end_user_id uuid, agent_id uuid, client_ip inet, user_agent text CHECK (octet_length(user_agent) <= 256), session_id text,
  tags text[], requested_model text, requested_group_id uuid, served_group_id uuid, deployment_id uuid, provider text,
  attempts smallint, fallback_used boolean, cache_hit boolean, stream boolean, usage_summary jsonb, cost_display numeric,
  trace_id text, mcp_server_id uuid, tool_name text, guardrail_ids uuid[], guardrail_summary jsonb,
  body_stored boolean NOT NULL DEFAULT false, sample_weight integer NOT NULL DEFAULT 1 CHECK (sample_weight >= 1),
  -- 认证失败的行没有租户：只可能带调用方给出的 8 位 key 前缀，永不带完整 key
  CONSTRAINT request_logs_auth_failure_has_no_tenant CHECK (outcome <> 'rejected_auth' OR (
    org_id IS NULL AND team_id IS NULL AND user_id IS NULL AND key_id IS NULL AND (key_prefix IS NULL OR char_length(key_prefix) = 8))),
  PRIMARY KEY (started_at, request_id)
) PARTITION BY RANGE (started_at);
CREATE TABLE request_logs_default PARTITION OF request_logs DEFAULT;
CREATE INDEX request_logs_org_started ON request_logs (org_id, started_at DESC);
CREATE INDEX request_logs_team_started ON request_logs (team_id, started_at DESC);
CREATE INDEX request_logs_key_started ON request_logs (key_id, started_at DESC);
CREATE INDEX request_logs_user_started ON request_logs (user_id, started_at DESC);
CREATE INDEX request_logs_session ON request_logs (session_id);
CREATE INDEX request_logs_served_group_started ON request_logs (served_group_id, started_at DESC);
CREATE INDEX request_logs_guardrails ON request_logs USING gin (guardrail_ids);
CREATE INDEX request_logs_failed_started ON request_logs (outcome, started_at DESC) WHERE outcome <> 'success';
CREATE INDEX request_logs_trace ON request_logs (trace_id) WHERE trace_id IS NOT NULL;
CREATE INDEX request_logs_tool_started ON request_logs (tool_name, started_at DESC) WHERE tool_name IS NOT NULL;
CREATE INDEX request_logs_mcp_server_started ON request_logs (mcp_server_id, started_at DESC) WHERE mcp_server_id IS NOT NULL;
CREATE INDEX request_logs_tags ON request_logs USING gin (tags);
CREATE INDEX request_logs_request_id_prefix ON request_logs (request_id text_pattern_ops);

CREATE TABLE request_log_bodies (
  started_at timestamptz NOT NULL, request_id text NOT NULL, team_id uuid NOT NULL, dek_id text NOT NULL,
  request_body bytea, response_body bytea, upstream_request bytea, truncated boolean NOT NULL,
  redactions jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (started_at, request_id)
) PARTITION BY RANGE (started_at);
CREATE TABLE request_log_bodies_default PARTITION OF request_log_bodies DEFAULT;
CREATE INDEX request_log_bodies_team ON request_log_bodies (team_id);

CREATE TABLE request_rollups (
  day date NOT NULL, org_id uuid, team_id uuid, project_id uuid, key_id uuid, user_id uuid, end_user_id uuid, agent_id uuid,
  served_group_id uuid, provider text, deployment_id uuid, route_family text, http_status smallint, cache_hit boolean, client_kind text,
  requests bigint NOT NULL DEFAULT 0, errors bigint NOT NULL DEFAULT 0, sampled_logs bigint NOT NULL DEFAULT 0,
  duration_ms_sum bigint NOT NULL DEFAULT 0, ttft_ms_sum bigint NOT NULL DEFAULT 0, ttft_count bigint NOT NULL DEFAULT 0,
  input_tokens bigint NOT NULL DEFAULT 0, output_tokens bigint NOT NULL DEFAULT 0,
  cache_read_tokens bigint NOT NULL DEFAULT 0, cache_write_tokens bigint NOT NULL DEFAULT 0,
  UNIQUE NULLS NOT DISTINCT (day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id, provider,
    deployment_id, route_family, http_status, cache_hit, client_kind)
) PARTITION BY RANGE (day);
CREATE TABLE request_rollups_default PARTITION OF request_rollups DEFAULT;

CREATE TABLE tool_call_rollups (
  day date NOT NULL, mcp_server_id uuid, tool_name text, org_id uuid, team_id uuid,
  calls bigint NOT NULL DEFAULT 0, errors bigint NOT NULL DEFAULT 0, duration_ms_sum bigint NOT NULL DEFAULT 0,
  UNIQUE NULLS NOT DISTINCT (day, mcp_server_id, tool_name, org_id, team_id)
) PARTITION BY RANGE (day);
CREATE TABLE tool_call_rollups_default PARTITION OF tool_call_rollups DEFAULT;

CREATE TABLE deployment_health_checks (
  check_id uuid NOT NULL, deployment_id uuid NOT NULL, model_group_id uuid, checked_at timestamptz NOT NULL,
  source text NOT NULL CHECK (source IN ('probe', 'manual', 'circuit')), status text NOT NULL, latency_ms integer CHECK (latency_ms >= 0),
  error_class text, error_message text, checked_by text, instance_id uuid,
  PRIMARY KEY (checked_at, check_id)
) PARTITION BY RANGE (checked_at);
CREATE TABLE deployment_health_checks_default PARTITION OF deployment_health_checks DEFAULT;
CREATE INDEX deployment_health_checks_deployment ON deployment_health_checks (deployment_id, checked_at DESC);

-- 请求日志的擦除请求（`request-logs/erasure`）：持久化，分批执行，崩溃后可续做。
CREATE TABLE request_log_erasures (
  id uuid PRIMARY KEY, requested_by text NOT NULL, org_id uuid REFERENCES organizations (id), user_id uuid REFERENCES users (id),
  end_user_id uuid REFERENCES end_users (id),
  state text NOT NULL CHECK (state IN ('pending', 'running', 'done', 'failed')),
  rows_done bigint NOT NULL DEFAULT 0 CHECK (rows_done >= 0), created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
  CHECK (num_nonnulls(user_id, end_user_id) = 1)
);

INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');
