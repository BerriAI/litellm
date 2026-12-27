DELETE FROM "LiteLLM_TelemetryReport" WHERE created_at < now() - make_interval(days => $1::int)
