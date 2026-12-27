INSERT INTO "LiteLLM_EndUserTable" AS r ("user_id", "blocked")
VALUES ($1, $2)
ON CONFLICT ("user_id") DO UPDATE
SET "blocked" = EXCLUDED."blocked"
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
