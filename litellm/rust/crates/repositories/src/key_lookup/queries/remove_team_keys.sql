DELETE FROM "LiteLLM_VerificationToken" WHERE team_id = ANY($1::text[])
