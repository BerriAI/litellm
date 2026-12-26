WITH open AS (
    SELECT a.approval_id, a.status
    FROM "LiteLLM_AgentApproval" AS a
    WHERE a.request_hash = $6
      AND a.user_id = $4
      AND a.agent_id = $2
      AND a.team_id = $3
      AND a.service_id = $5
      AND a.status IN ('pending', 'approved', 'denied')
      AND a.expires_at > NOW() AT TIME ZONE 'UTC'
),
used AS (
    UPDATE "LiteLLM_AgentApproval" AS a
    SET status = 'used'
    WHERE a.approval_id = (
        SELECT b.approval_id
        FROM "LiteLLM_AgentApproval" AS b
        WHERE b.approval_id IN (SELECT open.approval_id FROM open)
          AND b.status = 'approved'
          AND b.expires_at > NOW() AT TIME ZONE 'UTC'
        ORDER BY b.expires_at
        LIMIT 1
        FOR UPDATE SKIP LOCKED
    )
    RETURNING a.approval_id
),
asked AS (
    INSERT INTO "LiteLLM_AgentApproval"
        (approval_id, agent_id, team_id, user_id, service_id, request_hash, status, created_at, expires_at)
    SELECT $1, $2, $3, $4, $5, $6, 'pending', NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC' + make_interval(secs => $7)
    WHERE NOT EXISTS (SELECT 1 FROM used)
      AND NOT EXISTS (SELECT 1 FROM open WHERE open.status IN ('pending', 'denied'))
    RETURNING approval_id
)
SELECT found.approval_id AS "approval_id!", found.status AS "status!"
FROM (
    SELECT used.approval_id, 'used' AS status, 1 AS place FROM used
    UNION ALL
    SELECT open.approval_id, open.status, CASE open.status WHEN 'denied' THEN 2 ELSE 3 END
    FROM open
    WHERE open.status IN ('pending', 'denied')
    UNION ALL
    SELECT asked.approval_id, 'pending', 4 FROM asked
) AS found
ORDER BY found.place
LIMIT 1
