INSERT INTO "LiteLLM_ArtifactCommentTable" AS r ("artifact_id", "user_id", "parent_id", "body", "content_hash", "quote_start", "quote_end", "quote", "comment_id")
SELECT v."artifact_id",
        v."user_id",
        v."parent_id",
        v."body",
        v."content_hash",
        v."quote_start",
        v."quote_end",
        v."quote",
        gen_random_uuid()::text
FROM jsonb_populate_record(NULL::"LiteLLM_ArtifactCommentTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
