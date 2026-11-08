-- session summary read. KEYS: summary hash. Reply: nil, or {requests, cost units, served model}.
if redis.call('EXISTS', KEYS[1]) == 0 then
    return false
end
return redis.call('HMGET', KEYS[1], 'requests', 'cost_units', 'last_served_model')
