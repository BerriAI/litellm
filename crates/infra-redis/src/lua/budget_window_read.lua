-- budget_window_read: the spend of one budget window in nano units, or nil.
-- KEYS: counter.
return redis.call('GET', KEYS[1])
