UPDATE "LiteLLM_JWTKeyMapping" AS r
SET ("jwt_issuer", "jwt_claim_name", "jwt_claim_value", "token", "description", "is_active", "updated_at", "updated_by") = (
    SELECT CASE WHEN $2::jsonb ? 'jwt_issuer' THEN v."jwt_issuer" ELSE r."jwt_issuer" END,
        CASE WHEN $2::jsonb ? 'jwt_claim_name' THEN v."jwt_claim_name" ELSE r."jwt_claim_name" END,
        CASE WHEN $2::jsonb ? 'jwt_claim_value' THEN v."jwt_claim_value" ELSE r."jwt_claim_value" END,
        CASE WHEN $2::jsonb ? 'token' THEN v."token" ELSE r."token" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'is_active' THEN v."is_active" ELSE r."is_active" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END
    FROM jsonb_populate_record(NULL::"LiteLLM_JWTKeyMapping", $2::jsonb) AS v
)
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
