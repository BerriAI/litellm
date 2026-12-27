DELETE FROM "LiteLLM_ManagedFileTable" AS r
WHERE r."unified_file_id" = ANY($1::text[])
