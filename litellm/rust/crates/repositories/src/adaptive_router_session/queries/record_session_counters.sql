INSERT INTO "LiteLLM_AdaptiveRouterSession" AS r ("session_id", "router_name", "model_name", "classified_type", "misalignment_count", "stagnation_count", "disengagement_count", "satisfaction_count", "failure_count", "loop_count", "exhaustion_count", "last_user_content", "last_assistant_content", "tool_call_history", "pending_tool_calls", "turn_count", "last_processed_turn", "clean_credit_awarded", "terminal_status", "last_activity_at")
SELECT v."session_id",
        v."router_name",
        v."model_name",
        v."classified_type",
        CASE WHEN $1::jsonb ? 'misalignment_count' THEN v."misalignment_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'stagnation_count' THEN v."stagnation_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'disengagement_count' THEN v."disengagement_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'satisfaction_count' THEN v."satisfaction_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'failure_count' THEN v."failure_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'loop_count' THEN v."loop_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'exhaustion_count' THEN v."exhaustion_count" ELSE 0 END,
        v."last_user_content",
        v."last_assistant_content",
        CASE WHEN $1::jsonb ? 'tool_call_history' THEN ($1::jsonb ->> 'tool_call_history')::jsonb ELSE '[]'::jsonb END,
        CASE WHEN $1::jsonb ? 'pending_tool_calls' THEN ($1::jsonb ->> 'pending_tool_calls')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'turn_count' THEN v."turn_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'last_processed_turn' THEN v."last_processed_turn" ELSE -1 END,
        CASE WHEN $1::jsonb ? 'clean_credit_awarded' THEN v."clean_credit_awarded" ELSE false END,
        v."terminal_status",
        CASE WHEN $1::jsonb ? 'last_activity_at' THEN v."last_activity_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_AdaptiveRouterSession", $1::jsonb) AS v
ON CONFLICT ("session_id", "router_name", "model_name") DO UPDATE
SET ("classified_type", "misalignment_count", "stagnation_count", "disengagement_count", "satisfaction_count", "failure_count", "loop_count", "exhaustion_count", "last_user_content", "last_assistant_content", "tool_call_history", "pending_tool_calls", "turn_count", "last_processed_turn", "clean_credit_awarded", "terminal_status", "last_activity_at") = (
    SELECT CASE WHEN $2::jsonb ? 'classified_type' THEN v."classified_type" ELSE r."classified_type" END,
        CASE WHEN $2::jsonb ? 'misalignment_count' THEN v."misalignment_count" ELSE r."misalignment_count" END,
        CASE WHEN $2::jsonb ? 'stagnation_count' THEN v."stagnation_count" ELSE r."stagnation_count" END,
        CASE WHEN $2::jsonb ? 'disengagement_count' THEN v."disengagement_count" ELSE r."disengagement_count" END,
        CASE WHEN $2::jsonb ? 'satisfaction_count' THEN v."satisfaction_count" ELSE r."satisfaction_count" END,
        CASE WHEN $2::jsonb ? 'failure_count' THEN v."failure_count" ELSE r."failure_count" END,
        CASE WHEN $2::jsonb ? 'loop_count' THEN v."loop_count" ELSE r."loop_count" END,
        CASE WHEN $2::jsonb ? 'exhaustion_count' THEN v."exhaustion_count" ELSE r."exhaustion_count" END,
        CASE WHEN $2::jsonb ? 'last_user_content' THEN v."last_user_content" ELSE r."last_user_content" END,
        CASE WHEN $2::jsonb ? 'last_assistant_content' THEN v."last_assistant_content" ELSE r."last_assistant_content" END,
        CASE WHEN $2::jsonb ? 'tool_call_history' THEN ($2::jsonb ->> 'tool_call_history')::jsonb ELSE r."tool_call_history" END,
        CASE WHEN $2::jsonb ? 'pending_tool_calls' THEN ($2::jsonb ->> 'pending_tool_calls')::jsonb ELSE r."pending_tool_calls" END,
        CASE WHEN $2::jsonb ? 'turn_count' THEN v."turn_count" ELSE r."turn_count" END,
        CASE WHEN $2::jsonb ? 'last_processed_turn' THEN v."last_processed_turn" ELSE r."last_processed_turn" END,
        CASE WHEN $2::jsonb ? 'clean_credit_awarded' THEN v."clean_credit_awarded" ELSE r."clean_credit_awarded" END,
        CASE WHEN $2::jsonb ? 'terminal_status' THEN v."terminal_status" ELSE r."terminal_status" END,
        CASE WHEN $2::jsonb ? 'last_activity_at' THEN v."last_activity_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_AdaptiveRouterSession", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'tool_call_history', r."tool_call_history"::text,
    'pending_tool_calls', r."pending_tool_calls"::text,
    'last_activity_at', to_char(r."last_activity_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
