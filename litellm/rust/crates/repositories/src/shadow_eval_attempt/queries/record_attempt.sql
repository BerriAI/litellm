INSERT INTO "LiteLLM_ShadowEvalAttempt" AS r ("id", "job_id", "request_id", "outcome", "router_name", "tier", "real_model", "shadow_model", "confidence", "judge_cost", "shadow_cost", "real_cost", "real_classifier_cost", "shadow_classifier_cost", "real_cache_hit", "real_grade", "shadow_grade", "error")
SELECT $2,
        v."job_id",
        v."request_id",
        v."outcome",
        v."router_name",
        v."tier",
        v."real_model",
        v."shadow_model",
        v."confidence",
        CASE WHEN $1::jsonb ? 'judge_cost' THEN v."judge_cost" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'shadow_cost' THEN v."shadow_cost" ELSE 0 END,
        v."real_cost",
        CASE WHEN $1::jsonb ? 'real_classifier_cost' THEN v."real_classifier_cost" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'shadow_classifier_cost' THEN v."shadow_classifier_cost" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'real_cache_hit' THEN v."real_cache_hit" ELSE false END,
        v."real_grade",
        v."shadow_grade",
        v."error"
FROM jsonb_populate_record(NULL::"LiteLLM_ShadowEvalAttempt", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
