-- permit: renews or releases the concurrency permit of one request token (design §8.2,
-- A.3.3.1 D-C1/D-C3). Only the member `token` is touched; an expired permit is not renewed.
--
-- KEYS: permits; ARGV: 'renew' | 'release', token, ttl ms. Reply: permits renewed or removed.
if ARGV[1] == 'release' then
  return redis.call('ZREM', KEYS[1], ARGV[2])
end
local expiry = tonumber(redis.call('ZSCORE', KEYS[1], ARGV[2]))
local now = now_ms()
if expiry == nil or expiry <= now then
  return 0
end
local ttl = tonumber(ARGV[3])
redis.call('ZADD', KEYS[1], 'XX', int(now + ttl), ARGV[2])
if redis.call('PTTL', KEYS[1]) < ttl then
  redis.call('PEXPIRE', KEYS[1], ttl)
end
return 1
