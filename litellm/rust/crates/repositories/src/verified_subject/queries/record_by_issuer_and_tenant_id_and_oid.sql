SELECT to_jsonb(r) || jsonb_build_object(
    'verified_at', to_char(r."verified_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_VerifiedSubject" AS r
WHERE r."issuer" = $1
  AND r."tenant_id" = $2
  AND r."oid" = $3
