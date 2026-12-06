SELECT d.ai_tool,
       d.user_id AS "user_id!",
       COALESCE(SUM(d.spend), 0) AS "spend!",
       COALESCE(SUM(d.api_requests), 0)::bigint AS "total_requests!",
       COALESCE(SUM(d.successful_requests), 0)::bigint AS "successful_requests!",
       COALESCE(SUM(d.failed_requests), 0)::bigint AS "failed_requests!",
       COALESCE(SUM(d.prompt_tokens + d.completion_tokens), 0)::bigint AS "total_tokens!"
FROM "LiteLLM_DailyUserSpend" AS d
JOIN "LiteLLM_VerificationToken" AS k ON k.token = d.api_key
WHERE d.date >= $1
  AND d.date < $2
  AND d.user_id = $3
  AND ($5::boolean OR d.ai_tool <> '')
  AND ($4::text[] IS NULL OR d.ai_tool = ANY($4))
  AND k.team_id IS NULL
  AND k.project_id IS NULL
GROUP BY d.ai_tool, d.user_id
