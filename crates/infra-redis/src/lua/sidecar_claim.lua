-- one claim per (error class, window). KEYS: the claim key. ARGV: ttl seconds. Returns 1 for the
-- first caller, 0 for every later one.
if redis.call('SET', KEYS[1], '1', 'NX', 'EX', ARGV[1]) then
    return 1
end
return 0
