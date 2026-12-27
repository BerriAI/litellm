DELETE FROM "LiteLLM_TeamMembership" WHERE user_id = ANY($1::text[])
