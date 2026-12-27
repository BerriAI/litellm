INSERT INTO "LiteLLM_CustomerBudgetIncreaseRequest" AS r ("request_id", "customer_member_id", "requested_max_budget", "expires_at", "reason", "status", "submitted_by", "submitted_at")
SELECT CASE WHEN $1::jsonb ? 'request_id' THEN v."request_id" ELSE gen_random_uuid()::text END,
        v."customer_member_id",
        v."requested_max_budget",
        v."expires_at",
        v."reason",
        CASE WHEN $1::jsonb ? 'status' THEN v."status" ELSE 'pending_review' END,
        v."submitted_by",
        CASE WHEN $1::jsonb ? 'submitted_at' THEN v."submitted_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_CustomerBudgetIncreaseRequest", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
