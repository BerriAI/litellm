UPDATE "LiteLLM_GuardrailsTable" AS r
SET "litellm_params" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."guardrail_id" = $1
  AND r."updated_at" = ($2::timestamptz AT TIME ZONE 'UTC')
