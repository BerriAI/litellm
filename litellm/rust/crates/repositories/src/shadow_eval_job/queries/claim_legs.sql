INSERT INTO "LiteLLM_ShadowEvalJob" (id, group_id, target_type, target_id, router_name, router_names, models, direction, baseline_model, skip_same_model, judge_model, shadow_percentage, max_turns, max_budget, created_at, created_by, ends_at, rubric, rubric_version)
SELECT id, group_id, target_type, target_id, router_name, router_names, models, direction, baseline_model, skip_same_model, judge_model, shadow_percentage, max_turns, max_budget, created_at, created_by, ends_at, rubric, rubric_version
FROM jsonb_populate_recordset(NULL::"LiteLLM_ShadowEvalJob", $1::jsonb)
