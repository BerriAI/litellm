SELECT DISTINCT request_id, call_type FROM "LiteLLM_SpendLogs" WHERE request_id = ANY($1::text[])
AND status = 'success' AND spend > 0
