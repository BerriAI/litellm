INSERT INTO "LiteLLM_ChatUIMessage" (conversation_id, seq, id, role, parts, model, a2a_agent_id, status)
SELECT $1, ($2::integer + n)::integer, value->>'id', value->>'role', value->'parts',
       NULLIF(value->'model', 'null'::jsonb), value->>'a2a_agent_id', value->>'status'
FROM jsonb_array_elements($3::jsonb) WITH ORDINALITY AS items(value, n)
