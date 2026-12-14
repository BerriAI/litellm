CREATE TABLE "LiteLLM_ChangeRequest" (
    request_id UUID PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES "LiteLLM_TeamTable"(team_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    submitter_kind TEXT NOT NULL CHECK (submitter_kind IN ('user', 'key')),
    submitter_id TEXT NOT NULL CHECK (submitter_id <> ''),
    idempotency_key TEXT NOT NULL CHECK (idempotency_key <> ''),
    submit_fingerprint BYTEA NOT NULL CHECK (octet_length(submit_fingerprint) = 32),
    resource_type TEXT NOT NULL CHECK (resource_type <> ''),
    resource_id TEXT CHECK (resource_id <> ''),
    operation TEXT NOT NULL CHECK (operation IN ('create', 'update', 'retire')),
    status TEXT NOT NULL DEFAULT 'pending',
    current_revision INTEGER NOT NULL CHECK (current_revision >= 1),
    decided_by TEXT CHECK (decided_by <> ''),
    decided_at TIMESTAMPTZ(3),
    decision_note TEXT,
    audit_id TEXT UNIQUE REFERENCES "LiteLLM_AuditLog"(id) ON DELETE RESTRICT ON UPDATE CASCADE,
    created_at TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT change_request_submit_key UNIQUE (team_id, submitter_kind, submitter_id, idempotency_key),
    CONSTRAINT change_request_decision CHECK (
        (status IN ('pending', 'stale') AND decided_by IS NULL AND decided_at IS NULL AND decision_note IS NULL)
        OR (status IN ('applied', 'rejected', 'withdrawn') AND decided_by IS NOT NULL AND decided_at IS NOT NULL)
    ),
    CONSTRAINT change_request_applied_audit CHECK ((status = 'applied') = (audit_id IS NOT NULL)),
    CONSTRAINT change_request_target CHECK (operation = 'create' OR resource_id IS NOT NULL)
);

CREATE INDEX change_request_queue_idx ON "LiteLLM_ChangeRequest" (team_id, status, created_at, request_id);

CREATE TABLE "LiteLLM_ChangeRequestRevision" (
    request_id UUID NOT NULL REFERENCES "LiteLLM_ChangeRequest"(request_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    revision INTEGER NOT NULL CHECK (revision >= 1),
    base_version BIGINT CHECK (base_version >= 1),
    proposal JSONB NOT NULL CHECK (jsonb_typeof(proposal) = 'object'),
    review_snapshot JSONB NOT NULL CHECK (jsonb_typeof(review_snapshot) = 'object'),
    created_at TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (request_id, revision)
);

ALTER TABLE "LiteLLM_ChangeRequest"
    ADD CONSTRAINT change_request_current_revision
    FOREIGN KEY (request_id, current_revision)
    REFERENCES "LiteLLM_ChangeRequestRevision"(request_id, revision)
    ON DELETE NO ACTION ON UPDATE NO ACTION DEFERRABLE INITIALLY DEFERRED;

CREATE TABLE "LiteLLM_ChangeRequestOutbox" (
    event_id UUID PRIMARY KEY,
    request_id UUID NOT NULL,
    revision INTEGER NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('submitted', 'applied', 'rejected')),
    payload JSONB NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    created_at TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    available_at TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    delivery_attempts INTEGER NOT NULL DEFAULT 0 CHECK (delivery_attempts >= 0),
    lease_id UUID,
    exhausted_at TIMESTAMPTZ(3),
    delivered_at TIMESTAMPTZ(3),
    CONSTRAINT change_request_outbox_event UNIQUE (request_id, revision, event_type),
    CONSTRAINT change_request_outbox_revision FOREIGN KEY (request_id, revision)
        REFERENCES "LiteLLM_ChangeRequestRevision"(request_id, revision) ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE INDEX change_request_outbox_ready_idx
    ON "LiteLLM_ChangeRequestOutbox" (delivered_at, exhausted_at, available_at, event_id);

CREATE TABLE "LiteLLM_GovernedAgent" (
    agent_id TEXT PRIMARY KEY REFERENCES "LiteLLM_AgentsTable"(agent_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    owner_team_id TEXT NOT NULL REFERENCES "LiteLLM_TeamTable"(team_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    config_version BIGINT NOT NULL CHECK (config_version >= 1),
    retired_at TIMESTAMPTZ(3)
);

CREATE INDEX governed_agent_team_idx ON "LiteLLM_GovernedAgent" (owner_team_id, agent_id);
