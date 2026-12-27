UPDATE "LiteLLM_PerformanceAlertState" SET enabled = $1,
updated_at = now() AT TIME ZONE 'UTC' WHERE id = 1
