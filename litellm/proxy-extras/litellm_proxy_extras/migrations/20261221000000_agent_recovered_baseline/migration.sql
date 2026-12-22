SET LOCAL lock_timeout = '10s';

-- The first keyless version could be a creation or a first edit of a legacy agent.
DO $$
BEGIN
    ALTER TABLE "LiteLLM_AgentRevision"
        DROP CONSTRAINT IF EXISTS "revision_version",
        ADD CONSTRAINT "revision_version" CHECK (
            (version IS NOT NULL) = (status = 'deployed')
            AND CASE kind
                WHEN 'baseline' THEN made_from IS NULL AND version IN (0, 1)
                WHEN 'admin_create' THEN made_from IS NULL AND version = 1
                WHEN 'proposal_create' THEN made_from IS NULL AND (version IS NULL OR version = 1)
                ELSE made_from IS NOT NULL AND made_from >= 0 AND (version IS NULL OR version - 1 = made_from)
            END
        ) NOT VALID;
END $$;
