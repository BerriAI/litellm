DELETE FROM "LiteLLM_InvitationLink"
WHERE user_id = ANY($1::text[]) OR created_by = ANY($1::text[]) OR updated_by = ANY($1::text[])
