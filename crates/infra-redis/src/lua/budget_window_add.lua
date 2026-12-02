-- budget_window_add: adds a spend to the counter of one budget window and keeps the counter
-- only as long as its window can matter.
-- KEYS: counter. ARGV: amount in nano units, ttl ms.
redis.call('INCRBY', KEYS[1], ARGV[1])
redis.call('PEXPIRE', KEYS[1], ARGV[2])
return 1
