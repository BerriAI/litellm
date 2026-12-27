SELECT EXISTS(SELECT 1 FROM "LiteLLM_SpendLogs" WHERE request_id = $1) AS "billed!"
