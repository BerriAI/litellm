SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id, tpm_limit, rpm_limit,
       jsonb_strip_nulls(jsonb_build_object(
           'model_rpm_limit', metadata -> 'model_rpm_limit',
           'model_tpm_limit', metadata -> 'model_tpm_limit'
       )) AS metadata
FROM "LiteLLM_TeamTable"
WHERE organization_id = $1
) AS result
