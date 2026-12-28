SELECT r.request_id, r.guardrail_id,
       ARRAY(
           SELECT COALESCE(run->>'guardrail_status', '')
           FROM jsonb_array_elements(
               CASE WHEN jsonb_typeof(s.metadata->'guardrail_information') = 'array'
                    THEN s.metadata->'guardrail_information' ELSE '[]'::jsonb END
           ) AS run
           WHERE COALESCE(NULLIF(run->>'guardrail_id', ''), run->>'guardrail_name') = r.guardrail_id
       ) AS "statuses!",
       CASE WHEN jsonb_typeof(s.metadata) = 'string' THEN s.metadata #>> '{}' END AS "legacy?"
FROM "LiteLLM_SpendLogGuardrailIndex" AS r
JOIN "LiteLLM_SpendLogs" AS s ON s.request_id = r.request_id
WHERE ($1::text[] IS NULL OR r.guardrail_id = ANY($1))
  AND ($2::text IS NULL OR r.policy_id = $2)
  AND ($3::timestamptz IS NULL OR r.start_time >= ($3 AT TIME ZONE 'UTC'))
  AND ($4::timestamptz IS NULL OR r.start_time <= ($4 AT TIME ZONE 'UTC'))
ORDER BY r.start_time DESC, r.request_id DESC, r.guardrail_id DESC
