-- priority_queue_enqueue: adds a waiting request to a group queue unless a bound is reached.
-- Entries whose time to live ended (their instance crashed) are dropped first, so they never
-- count against a bound.
-- KEYS: queue (member -> order score), expiry (member -> expires ms),
--       principal (member -> expires ms, the members of one principal).
-- ARGV: member, order score, max len, max per principal, ttl ms.
-- Returns 1 accepted, 0 group full, -1 principal full.
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
local expired = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now_ms)
for _, member in ipairs(expired) do
  redis.call('ZREM', KEYS[1], member)
  redis.call('ZREM', KEYS[2], member)
end
redis.call('ZREMRANGEBYSCORE', KEYS[3], '-inf', now_ms)
if redis.call('ZSCORE', KEYS[1], ARGV[1]) then
  return 1
end
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[3]) then
  return 0
end
if redis.call('ZCARD', KEYS[3]) >= tonumber(ARGV[4]) then
  return -1
end
local ttl = tonumber(ARGV[5])
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
redis.call('ZADD', KEYS[2], now_ms + ttl, ARGV[1])
redis.call('ZADD', KEYS[3], now_ms + ttl, ARGV[1])
redis.call('PEXPIRE', KEYS[1], ttl)
redis.call('PEXPIRE', KEYS[2], ttl)
redis.call('PEXPIRE', KEYS[3], ttl)
return 1
