UPDATE "LiteLLM_ProxyModelTable" AS model
SET model_info = change.model_info,
    updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS change(model_id text, model_info jsonb)
WHERE model.model_id = change.model_id
