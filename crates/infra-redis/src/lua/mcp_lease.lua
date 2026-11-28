local t = redis.call('TIME')
local now_ms = t[1] * 1000 + math.floor(t[2] / 1000)
if ARGV[1] == 'acquire' then
  if redis.call('EXISTS', KEYS[1]) == 0 then
    return false
  end
  redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now_ms)
  local token = redis.call('HINCRBY', KEYS[1], 'lt', 1)
  local expires = now_ms + tonumber(ARGV[3])
  redis.call('ZADD', KEYS[2], expires, ARGV[2] .. '|' .. token)
  if redis.call('PTTL', KEYS[2]) < tonumber(ARGV[3]) then
    redis.call('PEXPIRE', KEYS[2], ARGV[3])
  end
  return {token, expires}
end
return redis.call('ZREM', KEYS[2], ARGV[2])
