-- iterations: counts one agent iteration of a session within its organization against
-- `max_iterations` (A.3.3.1 D-I1), domain `check_fixed` with cost 1.
--
-- KEYS: counter; ARGV: max, ttl ms. Reply: {1, count after} or {0, count}.
local max = tonumber(ARGV[1])
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
if not admits_fixed(max, 1, used) then
  return {0, used}
end
redis.call('SET', KEYS[1], int(used + 1), 'PX', tonumber(ARGV[2]))
return {1, used + 1}
