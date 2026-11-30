-- one minute of an alert window. KEYS: the minute's hash. ARGV: ttl seconds, count to add, value
-- (its maximum is kept), first sample ('' for none).
redis.call('HINCRBY', KEYS[1], 'n', ARGV[2])
local max = tonumber(redis.call('HGET', KEYS[1], 'max') or '0')
if tonumber(ARGV[3]) > max then
    redis.call('HSET', KEYS[1], 'max', ARGV[3])
end
if ARGV[4] ~= '' then
    redis.call('HSETNX', KEYS[1], 'first', ARGV[4])
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
return 1
