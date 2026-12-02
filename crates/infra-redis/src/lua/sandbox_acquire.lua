-- sandbox acquire: the sandbox of one session of one identity, created on first use. Entries that
-- were not used for the lifetime are dropped first; a new session beyond the cap evicts the least
-- recently used one. Time is Redis's own, so every gateway instance agrees on it.
-- KEYS: last-use sorted set, sandbox id hash; ARGV: session, new sandbox id, lifetime ms, cap.
-- Reply: the sandbox id of the session.
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local ttl = tonumber(ARGV[3])
local cap = tonumber(ARGV[4])
local stale = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now - ttl)
for _, session in ipairs(stale) do
  redis.call('ZREM', KEYS[1], session)
  redis.call('HDEL', KEYS[2], session)
end
local id = redis.call('HGET', KEYS[2], ARGV[1])
if not id then
  while redis.call('ZCARD', KEYS[1]) >= cap do
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0)
    redis.call('ZREM', KEYS[1], oldest[1])
    redis.call('HDEL', KEYS[2], oldest[1])
  end
  id = ARGV[2]
  redis.call('HSET', KEYS[2], ARGV[1], id)
end
redis.call('ZADD', KEYS[1], now, ARGV[1])
redis.call('PEXPIRE', KEYS[1], ttl)
redis.call('PEXPIRE', KEYS[2], ttl)
return id
