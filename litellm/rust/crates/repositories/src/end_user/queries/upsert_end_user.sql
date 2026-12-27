INSERT INTO "LiteLLM_EndUserTable" AS r ("user_id", "alias", "spend", "spend_reset_window", "allowed_model_region", "default_model", "models", "budget_id", "object_permission_id", "blocked")
SELECT v."user_id",
        v."alias",
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."spend_reset_window",
        v."allowed_model_region",
        v."default_model",
        CASE WHEN $1::jsonb ? 'models' THEN v."models" ELSE '{}' END,
        v."budget_id",
        v."object_permission_id",
        CASE WHEN $1::jsonb ? 'blocked' THEN v."blocked" ELSE false END
FROM jsonb_populate_record(NULL::"LiteLLM_EndUserTable", $1::jsonb) AS v
ON CONFLICT ("user_id") DO UPDATE
SET ("alias", "spend", "spend_reset_window", "allowed_model_region", "default_model", "models", "budget_id", "object_permission_id", "blocked") = (
    SELECT CASE WHEN $2::jsonb ? 'alias' THEN v."alias" ELSE r."alias" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'spend_reset_window' THEN v."spend_reset_window" ELSE r."spend_reset_window" END,
        CASE WHEN $2::jsonb ? 'allowed_model_region' THEN v."allowed_model_region" ELSE r."allowed_model_region" END,
        CASE WHEN $2::jsonb ? 'default_model' THEN v."default_model" ELSE r."default_model" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END
    FROM jsonb_populate_record(NULL::"LiteLLM_EndUserTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
