-- smart_affinity_get: the pin of a session, living ttl more from this read, or nil.
-- KEYS: pin. ARGV: ttl ms.
local value = redis.call('GET', KEYS[1])
if value then
  redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return value
