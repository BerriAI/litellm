-- A call admitted in generation ARGV[1] failed. KEYS: the breaker hash. ARGV: permit generation,
-- is_timeout (0 or 1), now ms, cooldown ms, key ttl seconds. Opens a closed breaker on a timeout
-- and reopens a half-open one on any failure, in a new generation; a stale permit, a non-timeout
-- failure while closed and any failure while open change nothing. Returns 1 when it opened.
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
local gen = tonumber(redis.call('HGET', KEYS[1], 'gen') or '0')
if gen ~= tonumber(ARGV[1]) then
    return 0
end
if state == 'closed' and ARGV[2] ~= '1' then
    return 0
end
if state ~= 'closed' and state ~= 'half_open' then
    return 0
end
redis.call('HSET', KEYS[1], 'state', 'open', 'until', tostring(tonumber(ARGV[3]) + tonumber(ARGV[4])), 'gen', tostring(gen + 1))
redis.call('EXPIRE', KEYS[1], ARGV[5])
return 1
