UPDATE "LiteLLM_PerformanceAlertState"
SET alerts_used = LEAST($1, alerts_used + $2) WHERE id = 1
