UPDATE "LiteLLM_InvitationLink"
SET is_accepted = true, updated_at = $3::timestamptz AT TIME ZONE 'UTC', updated_by = $4
WHERE id = $1 AND NOT is_accepted AND expires_at = ($2::timestamptz AT TIME ZONE 'UTC')
