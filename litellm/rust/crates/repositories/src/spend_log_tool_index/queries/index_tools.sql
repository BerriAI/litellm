INSERT INTO "LiteLLM_SpendLogToolIndex" (request_id, tool_name, start_time)
SELECT request_id, tool_name, start_time FROM jsonb_populate_recordset(NULL::"LiteLLM_SpendLogToolIndex", $1)
ON CONFLICT DO NOTHING
