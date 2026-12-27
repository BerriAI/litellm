SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE budget_id = ANY($1::text[]) ORDER BY token COLLATE "C" FOR UPDATE
) AS locked_rows
