-- A probe of generation ARGV[1] ended without a verdict on the classifier (its request was
-- cancelled). KEYS: the breaker hash. Hands the probe back: a half-open breaker of that generation
-- goes back to open with the cooldown already over, so the next caller becomes the probe. Returns
-- 1 when it did.
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
local gen = tonumber(redis.call('HGET', KEYS[1], 'gen') or '0')
if state == 'half_open' and gen == tonumber(ARGV[1]) then
    redis.call('HSET', KEYS[1], 'state', 'open', 'until', '0')
    return 1
end
return 0
