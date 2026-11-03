-- health_cas: moves breaker scopes to the states domain `transition` chose, all or none, only
-- while each still holds the state domain started from. Leaving probing releases the scope's
-- probe right. With a probe ttl it also takes the probe right of every scope (`SET NX` in effect:
-- nothing moves while a right is held), so the right and the move to probing are one step. The
-- script decides nothing: the target states come from the caller.
--
-- KEYS: state_1..state_n, probe_1..probe_n.
-- ARGV: probe ttl ms (0 = take no probe right), state ttl ms, then per scope: expected state,
--       expected until ms, new state, new until ms, cooldown ms (state 0 healthy, 1 cooling down,
--       2 probing; healthy is stored as no key).
-- Reply: {1, now ms} when applied, else {0, now ms, then per scope: state, until ms, cooldown ms}.
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local probe_ttl = tonumber(ARGV[1])
local state_ttl = tonumber(ARGV[2])
local scopes = #KEYS / 2

local function int(x)
  return string.format('%.0f', x)
end

local matches = true
local current = {}
for i = 1, scopes do
  local h = redis.call('HMGET', KEYS[i], 's', 'until', 'cd')
  local s, u, cd = tonumber(h[1]) or 0, tonumber(h[2]) or 0, tonumber(h[3]) or 0
  local base = 3 + (i - 1) * 5
  if s ~= tonumber(ARGV[base]) or u ~= tonumber(ARGV[base + 1]) then
    matches = false
  end
  if probe_ttl > 0 and redis.call('EXISTS', KEYS[scopes + i]) == 1 then
    matches = false
  end
  current[#current + 1] = s
  current[#current + 1] = u
  current[#current + 1] = cd
end
if not matches then
  local reply = {0, now}
  for i = 1, #current do
    reply[#reply + 1] = current[i]
  end
  return reply
end

for i = 1, scopes do
  local base = 3 + (i - 1) * 5
  local new_state = tonumber(ARGV[base + 2])
  if new_state == 0 then
    redis.call('DEL', KEYS[i])
  else
    redis.call('HSET', KEYS[i], 's', int(new_state), 'until', ARGV[base + 3], 'cd', ARGV[base + 4])
    redis.call('PEXPIRE', KEYS[i], state_ttl)
  end
  if probe_ttl > 0 then
    redis.call('SET', KEYS[scopes + i], '1', 'PX', int(probe_ttl))
  elseif new_state ~= 2 then
    redis.call('DEL', KEYS[scopes + i])
  end
end
return {1, now}
