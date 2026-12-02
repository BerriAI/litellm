-- A call asks to pass the breaker of one classifier. KEYS: the breaker hash. ARGV: now ms.
-- Returns {granted, generation}. A missing hash is a closed breaker of generation 0. When open and
-- the cooldown is over, the first caller takes the probe (state half_open) and every other caller
-- is refused: the check and the change happen in this one script.
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
local gen = tonumber(redis.call('HGET', KEYS[1], 'gen') or '0')
if state == 'closed' then
    return {1, gen}
end
if state == 'half_open' then
    return {0, gen}
end
local untilMs = tonumber(redis.call('HGET', KEYS[1], 'until') or '0')
if tonumber(ARGV[1]) >= untilMs then
    redis.call('HSET', KEYS[1], 'state', 'half_open')
    return {1, gen}
end
return {0, gen}
