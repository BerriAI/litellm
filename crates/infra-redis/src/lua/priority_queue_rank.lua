-- priority_queue_rank: the place of a waiting request among the live ones, nil when it is not
-- queued. Entries whose time to live ended are dropped first.
-- KEYS: queue, expiry. ARGV: member.
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
local expired = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now_ms)
for _, member in ipairs(expired) do
  redis.call('ZREM', KEYS[1], member)
  redis.call('ZREM', KEYS[2], member)
end
return redis.call('ZRANK', KEYS[1], ARGV[1])
