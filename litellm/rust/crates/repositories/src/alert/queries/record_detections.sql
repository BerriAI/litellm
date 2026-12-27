INSERT INTO "LiteLLM_Alert"
    (detection_key, type, resource_type, resource_id, window_start, window_end, evidence, created_at, updated_at)
SELECT detection_key, type, resource_type, resource_id, window_start, window_end, evidence,
    now() AT TIME ZONE 'UTC', now() AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS rows(detection_key text, type text, resource_type text,
    resource_id text, window_start timestamp, window_end timestamp, evidence jsonb)
WHERE NOT EXISTS (SELECT 1 FROM "LiteLLM_Alert" a WHERE a.detection_key = rows.detection_key)
ORDER BY resource_type, resource_id, type
LIMIT $2
ON CONFLICT (detection_key) DO NOTHING
