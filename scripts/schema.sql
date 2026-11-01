-- 唯一 DDL（SSOT）。应用：psql -1 -v ON_ERROR_STOP=1 -v schema_sha256=<本文件字节的 sha256> -f scripts/schema.sql
CREATE TABLE schema_meta (
  id smallint PRIMARY KEY CHECK (id = 1),
  schema_sha256 text NOT NULL CHECK (schema_sha256 ~ '^[0-9a-f]{64}$'),
  applied_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE organizations (
  id uuid PRIMARY KEY, name text NOT NULL, limit_policy jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX organizations_name_live ON organizations (name) WHERE deleted_at IS NULL;
CREATE TABLE teams (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), name text NOT NULL, limit_policy jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX teams_org_name_live ON teams (org_id, name) WHERE deleted_at IS NULL;
CREATE TABLE config_revision (
  org_id uuid REFERENCES organizations (id),
  revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX config_revision_scope ON config_revision (org_id) NULLS NOT DISTINCT;
INSERT INTO config_revision (org_id) VALUES (NULL);
-- 每个组织在插入时自动获得 revision 行（PF12；P2 建组织无需另写）
CREATE FUNCTION litellm_org_revision_row() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO config_revision (org_id) VALUES (NEW.id) ON CONFLICT DO NOTHING;
  RETURN NEW;
END
$$;
CREATE TRIGGER organizations_config_revision AFTER INSERT ON organizations
  FOR EACH ROW EXECUTE FUNCTION litellm_org_revision_row();
CREATE TABLE api_keys (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid NOT NULL REFERENCES teams (id),
  state text NOT NULL CHECK (state IN ('pending_claim','active','rotating','blocked','expired','revoked')),
  block_reasons text[] NOT NULL DEFAULT '{}' CHECK (block_reasons <@ ARRAY['admin','owner_disabled']::text[]),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK ((state = 'blocked') = (cardinality(block_reasons) > 0))
);
CREATE TABLE credentials (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), owner_user_id uuid, name text NOT NULL,
  credential_kind text NOT NULL CHECK (credential_kind IN ('api_key','aws','gcp_service_account','azure_client_secret',
    'azure_api_key','oauth_device','oauth_client_credentials','ibm_iam','oci_api_key','gdch_service_account',
    'workload_identity','integration_secret','tls_client','databricks_oauth')),
  allowed_provider text, allowed_origins text[] NOT NULL DEFAULT '{}',
  ciphertext bytea NOT NULL, wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK (owner_user_id IS NULL OR owner_org IS NOT NULL),
  CHECK (credential_kind <> 'workload_identity' OR owner_org IS NULL)
);
CREATE UNIQUE INDEX credentials_owner_name ON credentials (owner_org, name) NULLS NOT DISTINCT;
CREATE INDEX credentials_kek ON credentials (kek_id);
CREATE TABLE model_groups (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE UNIQUE INDEX model_groups_owner_name ON model_groups (owner_org, name) NULLS NOT DISTINCT;
CREATE TABLE deployments (
  id uuid PRIMARY KEY, model_group_id uuid NOT NULL REFERENCES model_groups (id), owner_org uuid REFERENCES organizations (id),
  provider text NOT NULL, endpoint jsonb NOT NULL, credential_id uuid REFERENCES credentials (id),
  admin_state text NOT NULL DEFAULT 'enabled' CHECK (admin_state IN ('enabled','disabled')),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE TABLE team_deks (
  team_id uuid PRIMARY KEY REFERENCES teams (id), wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE INDEX team_deks_kek ON team_deks (kek_id);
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
  entry_count integer NOT NULL CHECK (entry_count >= 0), load_report jsonb NOT NULL,
  source text NOT NULL CHECK (source IN ('embedded','remote')), source_url text,
  is_active boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(), activated_at timestamptz,
  UNIQUE (doc_kind, content_sha256), CHECK ((source = 'remote') = (source_url IS NOT NULL))
);
CREATE UNIQUE INDEX catalog_versions_one_active ON catalog_versions (doc_kind) WHERE is_active;
CREATE TABLE price_override_versions (
  revision bigint PRIMARY KEY CHECK (revision >= 0), content jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO price_override_versions (revision, content) VALUES (0, '{}');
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
INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');
