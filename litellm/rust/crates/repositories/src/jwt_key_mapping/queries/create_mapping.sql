INSERT INTO "LiteLLM_JWTKeyMapping" AS r ("id", "jwt_issuer", "jwt_claim_name", "jwt_claim_value", "token", "description", "is_active", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'id' THEN v."id" ELSE gen_random_uuid()::text END,
        CASE WHEN $1::jsonb ? 'jwt_issuer' THEN v."jwt_issuer" ELSE '' END,
        v."jwt_claim_name",
        v."jwt_claim_value",
        v."token",
        v."description",
        CASE WHEN $1::jsonb ? 'is_active' THEN v."is_active" ELSE true END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_JWTKeyMapping", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
