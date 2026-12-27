INSERT INTO "LiteLLM_ShadowEvalFunnel" (job_id)
SELECT unnest($1::text[])
ON CONFLICT (job_id) DO NOTHING
