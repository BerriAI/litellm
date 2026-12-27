SELECT count(*) AS "count!"
FROM "LiteLLM_AuditLog" AS r
WHERE (($1::jsonb ->> 'changed_by') IS NULL OR r.changed_by = ($1::jsonb ->> 'changed_by'))
    AND (($1::jsonb ->> 'changed_by_api_key') IS NULL OR r.changed_by_api_key = ($1::jsonb ->> 'changed_by_api_key'))
    AND (($1::jsonb ->> 'action') IS NULL OR r.action = ($1::jsonb ->> 'action'))
    AND (($1::jsonb ->> 'table_name') IS NULL OR r.table_name = ($1::jsonb ->> 'table_name'))
    AND (($1::jsonb ->> 'object_id') IS NULL OR r.object_id = ($1::jsonb ->> 'object_id'))
    AND (($1::jsonb ->> 'start_date') IS NULL OR r.updated_at >= (($1::jsonb ->> 'start_date')::timestamptz AT TIME ZONE 'UTC'))
    AND (($1::jsonb ->> 'end_date') IS NULL OR r.updated_at <= (($1::jsonb ->> 'end_date')::timestamptz AT TIME ZONE 'UTC'))
    AND (($1::jsonb ->> 'object_team_id') IS NULL OR (jsonb_typeof(r.before_value -> 'team_id') = 'string' AND r.before_value ->> 'team_id' LIKE '%' || ($1::jsonb ->> 'object_team_id') || '%')
        OR (jsonb_typeof(r.updated_values -> 'team_id') = 'string' AND r.updated_values ->> 'team_id' LIKE '%' || ($1::jsonb ->> 'object_team_id') || '%'))
    AND (($1::jsonb ->> 'object_key_hash') IS NULL OR (jsonb_typeof(r.before_value -> 'token') = 'string' AND r.before_value ->> 'token' LIKE '%' || ($1::jsonb ->> 'object_key_hash') || '%')
        OR (jsonb_typeof(r.updated_values -> 'token') = 'string' AND r.updated_values ->> 'token' LIKE '%' || ($1::jsonb ->> 'object_key_hash') || '%'))
    AND (($1::jsonb ->> 'search') IS NULL
        OR ($1::jsonb ->> 'search') IN (r.id, r.changed_by, r.object_id)
        OR ($2::text[] IS NULL AND r.changed_by_api_key = ($1::jsonb ->> 'search')))
    AND ($2::text[] IS NULL OR (
        r.table_name = ANY($2)
        AND r.changed_by_api_key IS DISTINCT FROM ($1::jsonb ->> 'search')
        AND r.changed_by_api_key IS DISTINCT FROM ($1::jsonb ->> 'changed_by')
    ))
