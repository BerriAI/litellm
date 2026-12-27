DELETE FROM "LiteLLM_EndUserTable" AS r
WHERE r."user_id" = ANY($1::text[])
