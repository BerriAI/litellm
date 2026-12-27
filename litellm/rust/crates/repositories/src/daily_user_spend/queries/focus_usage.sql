SELECT to_jsonb(result) || jsonb_build_object('created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT
    dus.id,
    dus.date,
    dus.user_id,
    dus.api_key,
    dus.model,
    dus.model_group,
    dus.custom_llm_provider,
    dus.prompt_tokens,
    dus.completion_tokens,
    dus.spend,
    dus.api_requests,
    dus.successful_requests,
    dus.failed_requests,
    dus.cache_creation_input_tokens,
    dus.cache_read_input_tokens,
    dus.created_at,
    dus.updated_at,
    vt.team_id,
    vt.key_alias as api_key_alias,
    tt.team_alias,
    ut.user_email as user_email,
    COALESCE(vt.organization_id, tt.organization_id) as organization_id,
    ot.organization_alias as organization_alias
FROM "LiteLLM_DailyUserSpend" dus
LEFT JOIN "LiteLLM_VerificationToken" vt ON dus.api_key = vt.token
LEFT JOIN "LiteLLM_TeamTable" tt ON vt.team_id = tt.team_id
LEFT JOIN "LiteLLM_UserTable" ut ON dus.user_id = ut.user_id
LEFT JOIN "LiteLLM_OrganizationTable" ot
    ON ot.organization_id = COALESCE(vt.organization_id, tt.organization_id)
WHERE ($1::timestamptz IS NULL OR dus.updated_at >= ($1 AT TIME ZONE 'UTC'))
  AND ($2::timestamptz IS NULL OR dus.updated_at <= ($2 AT TIME ZONE 'UTC'))
ORDER BY dus.date DESC, dus.created_at DESC
LIMIT $3::bigint
) AS result
