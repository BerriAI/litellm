UPDATE "LiteLLM_GuardrailsTable"
SET "litellm_params" = $1::text::jsonb
WHERE "guardrail_id" = $2 AND "litellm_params" = $3::text::jsonb
