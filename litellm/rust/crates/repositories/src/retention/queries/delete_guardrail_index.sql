DELETE FROM "LiteLLM_SpendLogGuardrailIndex"
WHERE ("request_id", "guardrail_id") IN (
    WITH RECURSIVE guardrails AS (
        (SELECT guardrail_id FROM "LiteLLM_SpendLogGuardrailIndex" ORDER BY guardrail_id LIMIT 1)
        UNION ALL
        SELECT (
            SELECT g.guardrail_id FROM "LiteLLM_SpendLogGuardrailIndex" g
            WHERE g.guardrail_id > guardrails.guardrail_id ORDER BY g.guardrail_id LIMIT 1
        )
        FROM guardrails WHERE guardrails.guardrail_id IS NOT NULL
    )
    SELECT expired.request_id, expired.guardrail_id FROM guardrails
    CROSS JOIN LATERAL (
        SELECT request_id, guardrail_id FROM "LiteLLM_SpendLogGuardrailIndex"
        WHERE guardrail_id = guardrails.guardrail_id AND start_time < $1::timestamp
        ORDER BY start_time
        LIMIT $2
    ) expired
    LIMIT $2
)
