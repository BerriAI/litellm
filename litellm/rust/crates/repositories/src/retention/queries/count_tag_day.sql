SELECT count(*) AS "remaining!" FROM (
    SELECT "id" FROM "LiteLLM_DailyTagSpend"
    WHERE "date" < $1
    LIMIT $2
) capped
