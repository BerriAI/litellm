SELECT jsonb_build_object('user_id', "user_id", 'assertion_b64', "assertion_b64") AS "row!: crate::RawJson"
FROM "LiteLLM_SSOIdentityAssertion"
WHERE "assertion_b64" IS NOT NULL
