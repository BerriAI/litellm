-- semantic cache put: stores one entry of a namespace, drops the expired ones and evicts the
-- oldest beyond the cap.
-- KEYS: vectors hash, payloads hash, expiry zset, order zset, order counter.
-- ARGV: id, vector bytes, payload bytes, ttl ms, cap. Reply: 1.
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local expired = redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', now)
for _, id in ipairs(expired) do
  redis.call('HDEL', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
  redis.call('ZREM', KEYS[3], id)
  redis.call('ZREM', KEYS[4], id)
end
local ttl = tonumber(ARGV[4])
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
redis.call('HSET', KEYS[2], ARGV[1], ARGV[3])
redis.call('ZADD', KEYS[3], now + ttl, ARGV[1])
redis.call('ZADD', KEYS[4], redis.call('INCR', KEYS[5]), ARGV[1])
local over = redis.call('ZCARD', KEYS[4]) - tonumber(ARGV[5])
while over > 0 do
  local oldest = redis.call('ZPOPMIN', KEYS[4])
  local id = oldest[1]
  redis.call('HDEL', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
  redis.call('ZREM', KEYS[3], id)
  over = over - 1
end
for i = 1, 5 do
  if redis.call('PTTL', KEYS[i]) < ttl then
    redis.call('PEXPIRE', KEYS[i], ttl)
  end
end
return 1
