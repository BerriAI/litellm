INSERT INTO "LiteLLM_InvitationLink" AS r ("user_id", "created_at", "expires_at", "created_by", "updated_at", "updated_by", "id")
SELECT v."user_id",
        v."created_at",
        v."expires_at",
        v."created_by",
        v."updated_at",
        v."updated_by",
        gen_random_uuid()::text
FROM jsonb_populate_record(NULL::"LiteLLM_InvitationLink", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'accepted_at', to_char(r."accepted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
