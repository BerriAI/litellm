DELETE FROM "LiteLLM_DailyTagSpend"
WHERE ("id") IN (
    SELECT "id" FROM "LiteLLM_DailyTagSpend"
    WHERE "date" < $1
    LIMIT $2
)
