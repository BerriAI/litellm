INSERT INTO "LiteLLM_DeprecatedVerificationToken" (id, token, active_token_id, revoke_at)
VALUES (gen_random_uuid()::text, $1, $2, ($3::timestamptz AT TIME ZONE 'UTC'))
ON CONFLICT (token) DO UPDATE SET active_token_id = EXCLUDED.active_token_id, revoke_at = EXCLUDED.revoke_at
