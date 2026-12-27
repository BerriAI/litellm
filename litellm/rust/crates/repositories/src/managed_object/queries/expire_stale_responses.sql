UPDATE "LiteLLM_ManagedObjectTable"
SET "status" = 'stale_expired'
WHERE "id" IN (
    SELECT "id" FROM "LiteLLM_ManagedObjectTable"
    WHERE "file_purpose" = 'response'
    AND "status" NOT IN ('completed', 'complete', 'failed', 'expired', 'cancelled', 'stale_expired')
    AND "created_at" < ($1::timestamptz AT TIME ZONE 'UTC')
    ORDER BY "created_at" ASC
    LIMIT $2
)
