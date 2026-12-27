UPDATE "LiteLLM_UserTable"
SET teams = ARRAY(
    SELECT kept.team_id FROM unnest(teams) WITH ORDINALITY AS kept(team_id, position)
    WHERE kept.team_id <> ALL($1::text[])
    ORDER BY kept.position
)
WHERE user_id IN (
    SELECT user_id FROM "LiteLLM_UserTable" WHERE teams && $1::text[] ORDER BY user_id COLLATE "C" FOR UPDATE
)
