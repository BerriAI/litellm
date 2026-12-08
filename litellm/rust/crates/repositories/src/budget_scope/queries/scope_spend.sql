SELECT d.ai_tool,
       d.user_id,
       COALESCE(SUM(d.spend), 0) AS "spend!",
       COALESCE(SUM(d.api_requests), 0)::bigint AS "total_requests!",
       COALESCE(SUM(d.successful_requests), 0)::bigint AS "successful_requests!",
       COALESCE(SUM(d.failed_requests), 0)::bigint AS "failed_requests!",
       COALESCE(SUM(d.prompt_tokens + d.completion_tokens), 0)::bigint AS "total_tokens!"
FROM "LiteLLM_DailyScopeSpend" AS d
WHERE d.date >= $1
  AND d.date < $2
  AND ($8::boolean OR d.ai_tool <> '')
  AND ($3::text[] IS NULL OR d.team_id = ANY($3))
  AND ($4::text IS NULL OR EXISTS (
      SELECT 1 FROM "LiteLLM_TeamTable" AS t WHERE t.team_id = d.team_id AND t.organization_id = $4
  ))
  AND ($5::text[] IS NULL OR d.user_id = ANY($5))
  AND ($6::text[] IS NULL OR d.ai_tool = ANY($6))
  AND d.user_id <> ALL($7::text[])
GROUP BY d.ai_tool, d.user_id
