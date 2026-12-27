DELETE FROM "LiteLLM_OrganizationMembership" WHERE user_id = ANY($1::text[])
