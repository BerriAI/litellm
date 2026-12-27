UPDATE "LiteLLM_InvitationLink"
SET is_accepted = false, accepted_at = NULL, updated_at = $2::timestamptz AT TIME ZONE 'UTC', updated_by = $3
WHERE id = $1 AND is_accepted
