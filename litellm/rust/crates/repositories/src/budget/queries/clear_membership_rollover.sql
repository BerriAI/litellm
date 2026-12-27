UPDATE "LiteLLM_TeamMembership" SET rollover_credit = NULL WHERE budget_id = $1 AND rollover_credit IS NOT NULL
