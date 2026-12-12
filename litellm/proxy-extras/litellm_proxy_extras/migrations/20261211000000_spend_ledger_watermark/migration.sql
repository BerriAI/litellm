SET LOCAL lock_timeout = '10s';
CREATE TABLE IF NOT EXISTS "LiteLLM_SpendLedger" (
    "seq" BIGSERIAL PRIMARY KEY,
    "txid" BIGINT NOT NULL DEFAULT txid_current(),
    "delivery_id" TEXT NOT NULL,
    "request_id" TEXT NOT NULL,
    "accounting_payload" JSONB NOT NULL,
    "is_batch" BOOLEAN NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_SpendLedger_delivery_id_key"
    ON "LiteLLM_SpendLedger" ("delivery_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLedger_txid_seq_idx"
    ON "LiteLLM_SpendLedger" ("txid", "seq");
CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLedger_request_id_idx"
    ON "LiteLLM_SpendLedger" ("request_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLedger_is_batch_created_at_idx"
    ON "LiteLLM_SpendLedger" ("is_batch", "created_at");

CREATE TABLE IF NOT EXISTS "LiteLLM_SpendLedgerWatermark" (
    "id" INTEGER PRIMARY KEY DEFAULT 1,
    "txid" BIGINT NOT NULL DEFAULT 0,
    "seq" BIGINT NOT NULL DEFAULT 0,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "LiteLLM_SpendLedgerDeadLetter" (
    "seq" BIGINT PRIMARY KEY,
    "delivery_id" TEXT NOT NULL,
    "request_id" TEXT NOT NULL,
    "accounting_payload" JSONB NOT NULL,
    "error" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "resolved_at" TIMESTAMP(3)
);
CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLedgerDeadLetter_request_id_idx"
    ON "LiteLLM_SpendLedgerDeadLetter" ("request_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLedgerDeadLetter_resolved_at_idx"
    ON "LiteLLM_SpendLedgerDeadLetter" ("resolved_at");
