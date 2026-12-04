-- priority_queue_remove: drops a waiting request from a group queue.
-- KEYS: queue, expiry, principal members. ARGV: member.
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('ZREM', KEYS[3], ARGV[1])
return 1
