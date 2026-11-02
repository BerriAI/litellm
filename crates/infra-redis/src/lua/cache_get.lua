-- cache get: the stored entry bytes of one cache key and their remaining lifetime, or nil.
-- KEYS: entry. Reply: {bulk string, pttl ms} | nil.
local value = redis.call('GET', KEYS[1])
if not value then
  return false
end
return {value, redis.call('PTTL', KEYS[1])}
