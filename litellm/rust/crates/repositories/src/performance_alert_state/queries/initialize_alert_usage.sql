UPDATE "LiteLLM_PerformanceAlertState" SET alerts_used = (
    SELECT COUNT(*) FROM (SELECT 1 FROM "LiteLLM_Alert"
    WHERE type = ANY($2::text[]) LIMIT $1) existing
) WHERE id = 1 AND alerts_used IS NULL
