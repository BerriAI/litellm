INSERT INTO "LiteLLM_TelemetryReport" (id, window_start, window_end, report, created_at)
VALUES ($1, $2, $3, $4::jsonb, NOW() AT TIME ZONE 'UTC')
ON CONFLICT (id) DO UPDATE SET window_end = EXCLUDED.window_end, report = EXCLUDED.report
