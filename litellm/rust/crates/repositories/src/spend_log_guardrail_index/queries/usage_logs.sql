SELECT to_jsonb(r) || jsonb_build_object(
    'start_time', to_char(r."start_time", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_SpendLogGuardrailIndex" AS r
WHERE ($1::text[] IS NULL OR r."guardrail_id" = ANY($1))
  AND ($2::text IS NULL OR r."policy_id" = $2)
  AND ($3::timestamptz IS NULL OR r."start_time" >= ($3 AT TIME ZONE 'UTC'))
  AND ($4::timestamptz IS NULL OR r."start_time" <= ($4 AT TIME ZONE 'UTC'))
ORDER BY r."start_time" DESC, r."request_id" DESC, r."guardrail_id" DESC LIMIT $5 OFFSET $6
