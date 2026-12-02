-- The probe of generation ARGV[1] succeeded. KEYS: the breaker hash. Closes the breaker only when
-- it is half open in that generation; returns 1 when it closed.
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
local gen = tonumber(redis.call('HGET', KEYS[1], 'gen') or '0')
if state == 'half_open' and gen == tonumber(ARGV[1]) then
    redis.call('HSET', KEYS[1], 'state', 'closed')
    redis.call('HDEL', KEYS[1], 'until')
    return 1
end
return 0
