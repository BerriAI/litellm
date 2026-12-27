INSERT INTO "LiteLLM_UserNotifications" AS r ("request_id", "user_id", "models", "justification", "status")
SELECT v."request_id",
        v."user_id",
        v."models",
        v."justification",
        v."status"
FROM jsonb_populate_record(NULL::"LiteLLM_UserNotifications", $1::jsonb) AS v
ON CONFLICT ("request_id") DO NOTHING
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
