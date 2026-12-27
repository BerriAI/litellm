WITH result AS (
    WITH tagged AS (
        SELECT logs.spend, tags.repos[1] AS repo, tags.branches[1] AS branch
        FROM "LiteLLM_SpendLogs" AS logs
        CROSS JOIN LATERAL (
            SELECT array_agg(DISTINCT substring(tag FROM 6))
                       FILTER (WHERE starts_with(tag, 'repo:')) AS repos,
                   array_agg(DISTINCT substring(tag FROM 8))
                       FILTER (WHERE starts_with(tag, 'branch:')) AS branches
            FROM jsonb_array_elements_text(
                CASE WHEN jsonb_typeof(logs.request_tags) = 'array'
                     THEN logs.request_tags ELSE '[]'::jsonb END
            ) AS tag
        ) AS tags
        WHERE logs."startTime" >= $1::text::timestamp AND logs."startTime" < $2::text::timestamp
          AND cardinality(tags.repos) = 1 AND cardinality(tags.branches) = 1
          AND CASE logs.metadata -> 'litellm_roi_estimator'
              WHEN 'true'::jsonb THEN false
              WHEN 'false'::jsonb THEN true
              ELSE NOT coalesce(logs.request_tags ? 'litellm-roi-estimator', false)
          END
    )
    SELECT CASE WHEN $4 THEN lower(repo) ELSE repo END AS repo,
           branch, sum(spend)::double precision AS spend, count(*)::integer AS requests
    FROM tagged
    WHERE branch <> '' AND (CASE WHEN $4 THEN lower(repo) ELSE repo END)
          IN (SELECT jsonb_array_elements_text($3::jsonb))
    GROUP BY 1, 2
    ORDER BY 1, 2
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
