-- login throttle (design §8.21.10, D11). Counters and bans only; the numbers that define the
-- policy (limits, windows, delay base and cap, alert level) come from domain through ARGV.
-- Source keys share the hash tag {src:<source>}; username keys the tag {user:<digest>}.
--
-- ARGV[1] selects the operation:
--   ban        KEYS: ban.                           Reply: {banned, retry_after_ms}
--   src_fail   KEYS: ban, count, pair.              ARGV: max_failures, window_ms, ban_ms
--              Reply: {banned, retry_after_ms}
--   user_read  KEYS: count.                         ARGV: delay_base_ms, delay_cap_ms
--              Reply: {failures, delay_ms}
--   user_fail  KEYS: count.                         ARGV: delay_base_ms, delay_cap_ms, window_ms,
--              alert_at.                            Reply: {failures, delay_ms, alert}
--   clear      KEYS: any.                           Reply: {keys removed}
local op = ARGV[1]

local function bump(key, window_ms)
  local n = redis.call('INCR', key)
  if n == 1 then
    redis.call('PEXPIRE', key, window_ms)
  end
  return n
end

local function delay_ms(failures, base, cap)
  if failures < 1 then
    return 0
  end
  return math.floor(math.min(cap, base * 2 ^ (failures - 1)))
end

local function ban_left(key)
  local left = redis.call('PTTL', key)
  if left > 0 then
    return left
  end
  return 0
end

if op == 'ban' then
  local left = ban_left(KEYS[1])
  return {left > 0 and 1 or 0, left}
elseif op == 'src_fail' then
  local left = ban_left(KEYS[1])
  if left > 0 then
    return {1, left}
  end
  local max_failures = tonumber(ARGV[2])
  local window_ms = tonumber(ARGV[3])
  local ban_ms = tonumber(ARGV[4])
  local source = bump(KEYS[2], window_ms)
  local pair = bump(KEYS[3], window_ms)
  if source >= max_failures or pair >= max_failures then
    redis.call('SET', KEYS[1], '1', 'PX', ban_ms)
    redis.call('DEL', KEYS[2], KEYS[3])
    return {1, ban_ms}
  end
  return {0, 0}
elseif op == 'user_read' then
  local failures = tonumber(redis.call('GET', KEYS[1]) or '0')
  return {failures, delay_ms(failures, tonumber(ARGV[2]), tonumber(ARGV[3]))}
elseif op == 'user_fail' then
  local failures = bump(KEYS[1], tonumber(ARGV[4]))
  local alert = 0
  if failures == tonumber(ARGV[5]) then
    alert = 1
  end
  return {failures, delay_ms(failures, tonumber(ARGV[2]), tonumber(ARGV[3])), alert}
elseif op == 'clear' then
  return {redis.call('DEL', unpack(KEYS))}
end
return redis.error_reply('unknown operation')
