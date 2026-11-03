-- health_read: the breaker state of each given scope and whether its probe right is held.
--
-- KEYS: state_1, probe_1, state_2, probe_2, ...
-- Reply: {now ms, then per scope: state, until ms, cooldown ms, probe held (0/1)}; state is
--        0 healthy (absent), 1 cooling down, 2 probing.
local t = redis.call('TIME')
local reply = {tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)}
for i = 1, #KEYS, 2 do
  local h = redis.call('HMGET', KEYS[i], 's', 'until', 'cd')
  reply[#reply + 1] = tonumber(h[1]) or 0
  reply[#reply + 1] = tonumber(h[2]) or 0
  reply[#reply + 1] = tonumber(h[3]) or 0
  reply[#reply + 1] = redis.call('EXISTS', KEYS[i + 1])
end
return reply
