SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH filtered AS (
        SELECT budget_id, max_budget, soft_budget, tpm_limit, rpm_limit, tpd_limit,
               budget_duration, budget_limits, budget_reset_at, created_at, updated_at,
               CASE WHEN $2::text[] && ARRAY['budget_duration','-budget_duration']
                    THEN (
                SELECT EXTRACT(EPOCH FROM (
                    (CURRENT_TIMESTAMP AT TIME ZONE 'UTC') +
                    (parts[1] || ' ' || CASE parts[2]
                        WHEN 's' THEN 'seconds' WHEN 'm' THEN 'minutes' WHEN 'h' THEN 'hours'
                        WHEN 'd' THEN 'days' WHEN 'w' THEN 'weeks' WHEN 'mo' THEN 'months' END)::interval
                    - (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
                )) FROM regexp_match(
                    CASE lower(trim(budget_duration))
                        WHEN 'hourly' THEN '1h' WHEN 'daily' THEN '24h'
                        WHEN 'weekly' THEN '7d' WHEN 'monthly' THEN '30d'
                        ELSE CASE WHEN octet_length(budget_duration) = length(budget_duration) THEN budget_duration
                            ELSE translate(budget_duration, $5::text, $6::text) END END,
                    '^([0-9]+)(mo|[smhdw])'
                ) AS duration(parts)
            )
               END AS duration_seconds
        FROM "LiteLLM_BudgetTable"
        WHERE NOT EXISTS (
            SELECT 1 FROM jsonb_array_elements($1::jsonb) AS terms(item)
            WHERE (CASE item ->> 'key'
                WHEN 'budget_duration.in' THEN budget_duration IN (SELECT jsonb_array_elements_text(item->'value'))
                WHEN 'budget_duration.is_null' THEN (budget_duration IS NULL) = (item->>'value')::boolean
                WHEN 'max_budget.gte' THEN max_budget >= (item->>'value')::double precision
                WHEN 'max_budget.lte' THEN max_budget <= (item->>'value')::double precision
                WHEN 'max_budget.is_null' THEN (max_budget IS NULL) = (item->>'value')::boolean
                WHEN 'created_at.gte' THEN created_at >= ((item->>'value')::timestamptz AT TIME ZONE 'UTC')
                WHEN 'created_at.lte' THEN created_at <= ((item->>'value')::timestamptz AT TIME ZONE 'UTC')
                WHEN 'search' THEN EXISTS (
                    SELECT 1 FROM jsonb_array_elements(item -> 'value') AS targets(entry)
                    WHERE entry->>0 = 'budget_id' AND budget_id ILIKE (entry->>1) ESCAPE '\'
                )
            END) IS NOT TRUE
        )
    )
    SELECT budget_id, max_budget, soft_budget, tpm_limit, rpm_limit, tpd_limit,
           budget_duration, budget_limits,
           to_char(budget_reset_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"') AS budget_reset_at,
           to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"') AS created_at,
           to_char(updated_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"') AS updated_at
    FROM filtered
    ORDER BY
        CASE ($2::text[])[1] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[1] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[1] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[1] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[1] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[1] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[1] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[1] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[1] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[1] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[2] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[2] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[2] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[2] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[2] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[2] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[2] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[2] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[2] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[2] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[3] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[3] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[3] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[3] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[3] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[3] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[3] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[3] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[3] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[3] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[4] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[4] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[4] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[4] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[4] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[4] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[4] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[4] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[4] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[4] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[5] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[5] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[5] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[5] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[5] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[5] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[5] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[5] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[5] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[5] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[6] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[6] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[6] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[6] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[6] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[6] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[6] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[6] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[6] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[6] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST,
        CASE ($2::text[])[7] WHEN 'budget_id' THEN budget_id END ASC NULLS LAST,
        CASE ($2::text[])[7] WHEN '-budget_id' THEN budget_id END DESC NULLS LAST,
        CASE ($2::text[])[7] WHEN 'created_at' THEN created_at END ASC NULLS LAST,
        CASE ($2::text[])[7] WHEN '-created_at' THEN created_at END DESC NULLS LAST,
        CASE ($2::text[])[7] WHEN 'max_budget' THEN max_budget END ASC NULLS LAST,
        CASE ($2::text[])[7] WHEN '-max_budget' THEN max_budget END DESC NULLS FIRST,
        CASE ($2::text[])[7] WHEN 'tpm_limit' THEN tpm_limit WHEN 'rpm_limit' THEN rpm_limit WHEN 'tpd_limit' THEN tpd_limit END ASC NULLS LAST,
        CASE ($2::text[])[7] WHEN '-tpm_limit' THEN tpm_limit WHEN '-rpm_limit' THEN rpm_limit WHEN '-tpd_limit' THEN tpd_limit END DESC NULLS FIRST,
        CASE ($2::text[])[7] WHEN 'budget_duration' THEN duration_seconds END ASC NULLS LAST,
        CASE ($2::text[])[7] WHEN '-budget_duration' THEN duration_seconds END DESC NULLS LAST
    LIMIT $3 OFFSET $4
) AS result
