SELECT count(*) AS "count!"
FROM "LiteLLM_MemoryTable" AS r
WHERE r."scope" IS NULL AND ($1 OR r."user_id" = $2 OR r."team_id" = $3)
    AND ($4::text IS NULL OR starts_with(r."key", $4) OR r."memory_id" = $4)
    AND ($5::text IS NULL OR starts_with(r."key", $5))
    AND ($6::text IS NULL OR r."key" = $6)
