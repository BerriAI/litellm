-- smart_adaptive_session_set: replaces the sealed context of an adaptive router session.
-- KEYS: context. ARGV: sealed bytes, ttl ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
