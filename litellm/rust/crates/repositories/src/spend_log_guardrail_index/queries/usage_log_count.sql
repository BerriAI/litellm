SELECT count(*) AS "count!"
FROM "LiteLLM_SpendLogGuardrailIndex" AS r
WHERE ($1::text[] IS NULL OR r."guardrail_id" = ANY($1))
  AND ($2::text IS NULL OR r."policy_id" = $2)
  AND ($3::timestamptz IS NULL OR r."start_time" >= ($3 AT TIME ZONE 'UTC'))
  AND ($4::timestamptz IS NULL OR r."start_time" <= ($4 AT TIME ZONE 'UTC'))
