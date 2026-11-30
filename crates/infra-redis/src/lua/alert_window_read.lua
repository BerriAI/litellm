-- one minute of an alert window. KEYS: the minute's hash. Reply: nil, or {n, max, first}.
if redis.call('EXISTS', KEYS[1]) == 0 then
    return false
end
return redis.call('HMGET', KEYS[1], 'n', 'max', 'first')
