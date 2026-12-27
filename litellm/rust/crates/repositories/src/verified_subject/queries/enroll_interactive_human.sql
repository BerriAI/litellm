INSERT INTO "LiteLLM_VerifiedSubject" AS r ("issuer", "tenant_id", "oid", "user_id", "verified_via", "subject_id")
SELECT v."issuer",
        v."tenant_id",
        v."oid",
        v."user_id",
        CASE WHEN $1::jsonb ? 'verified_via' THEN v."verified_via" ELSE 'sso_interactive' END,
        gen_random_uuid()::text
FROM jsonb_populate_record(NULL::"LiteLLM_VerifiedSubject", $1::jsonb) AS v
ON CONFLICT ("issuer", "tenant_id", "oid") DO NOTHING
RETURNING to_jsonb(r) || jsonb_build_object(
    'verified_at', to_char(r."verified_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
