SELECT to_jsonb(result) || jsonb_build_object('budget_reset_at', to_char(result."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT budget_limits, budget_duration, budget_reset_at FROM "LiteLLM_VerificationToken" WHERE "token" = $1::text FOR UPDATE
) AS result
