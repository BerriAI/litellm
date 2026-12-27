DELETE FROM "LiteLLM_DeprecatedVerificationToken" AS r
WHERE r."revoke_at" < ($1::timestamptz AT TIME ZONE 'UTC')
