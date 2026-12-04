-- semantic cache read: the id and vector bytes of every live entry of a namespace.
-- KEYS: vectors hash, expiry zset. Reply: flat array {id, vector, id, vector, ...}.
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local ids = redis.call('ZRANGEBYSCORE', KEYS[2], '(' .. now, '+inf')
local out = {}
for _, id in ipairs(ids) do
  local vector = redis.call('HGET', KEYS[1], id)
  if vector then
    out[#out + 1] = id
    out[#out + 1] = vector
  end
end
return out
