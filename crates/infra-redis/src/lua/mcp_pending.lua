if ARGV[1] == 'register' then
  if redis.call('EXISTS', KEYS[1]) == 0 then
    return false
  end
  local t = redis.call('TIME')
  local now_ms = t[1] * 1000 + math.floor(t[2] / 1000)
  redis.call('HSET', KEYS[2], ARGV[2], ARGV[3] .. '|' .. string.format('%d', now_ms + tonumber(ARGV[4])))
  if redis.call('PTTL', KEYS[2]) < tonumber(ARGV[4]) then
    redis.call('PEXPIRE', KEYS[2], ARGV[4])
  end
  return 1
end
local value = redis.call('HGET', KEYS[2], ARGV[2])
if not value then
  return false
end
local t = redis.call('TIME')
local now_ms = t[1] * 1000 + math.floor(t[2] / 1000)
local instance, expires = string.match(value, '^(.*)|(%d+)$')
if not instance or tonumber(expires) <= now_ms then
  redis.call('HDEL', KEYS[2], ARGV[2])
  return false
end
return instance
