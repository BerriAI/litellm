INSERT INTO "LiteLLM_SkillsTable" AS r ("skill_id", "display_title", "description", "instructions", "source", "latest_version", "file_name", "file_type", "metadata", "created_by", "updated_by", "updated_at", "file_content")
SELECT CASE WHEN $1::jsonb ? 'skill_id' THEN v."skill_id" ELSE gen_random_uuid()::text END,
        v."display_title",
        v."description",
        v."instructions",
        CASE WHEN $1::jsonb ? 'source' THEN v."source" ELSE 'custom' END,
        v."latest_version",
        v."file_name",
        v."file_type",
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."created_by",
        v."updated_by",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'),
        $2::bytea
FROM jsonb_populate_record(NULL::"LiteLLM_SkillsTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_content', replace(encode(r."file_content", 'base64'), E'\n', ''),
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
