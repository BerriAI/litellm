-- Prelude of every limiter script (plan D12). A windowed counter is a hash {w, cur, prev}; its
-- arithmetic is domain `ratelimit::{rotate, check, check_fixed}` in the same integer form. Every
-- value stays below 2^53 (rates <= 1e10, a 60 000 ms window), so Lua doubles are exact.
local WINDOW_MS = 60000
local DAY_MS = 86400000
local WINDOW_TTL_MS = 120000
local DAY_TTL_MS = 172800000

-- An integer as its decimal digits (`tostring` would switch to exponent form above 1e14).
local function int(x)
  return string.format('%.0f', x)
end

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

-- domain `rotate`: the counter seen from window `index`. A stored window ahead of `index` (clock
-- skew) keeps its counts and reports no elapsed time, i.e. full previous weight.
local function read_window(key, index)
  local h = redis.call('HMGET', key, 'w', 'cur', 'prev')
  local w = tonumber(h[1])
  if w == nil or index > w + 1 then
    return {w = index, cur = 0, prev = 0, skewed = false}
  end
  if index == w + 1 then
    return {w = index, cur = 0, prev = tonumber(h[2]) or 0, skewed = false}
  end
  return {w = w, cur = tonumber(h[2]) or 0, prev = tonumber(h[3]) or 0, skewed = index < w}
end

local function elapsed_of(c, now)
  if c.skewed then
    return 0
  end
  return now - c.w * WINDOW_MS
end

local function estimate_scaled(c, elapsed)
  return c.prev * (WINDOW_MS - elapsed) + c.cur * WINDOW_MS
end

-- domain `check`: limit 0 and a cost above the limit never pass.
local function admits(limit, cost, c, elapsed)
  if limit == 0 or cost > limit then
    return false
  end
  return c.prev * (WINDOW_MS - elapsed) + (c.cur + cost) * WINDOW_MS <= limit * WINDOW_MS
end

-- domain `check_fixed`.
local function admits_fixed(limit, cost, used)
  return limit ~= 0 and used + cost <= limit
end

local function write_window(key, c)
  redis.call('HSET', key, 'w', int(c.w), 'cur', int(c.cur), 'prev', int(c.prev))
  redis.call('PEXPIRE', key, WINDOW_TTL_MS)
end

local function add_current(key, add)
  local c = read_window(key, math.floor(now_ms() / WINDOW_MS))
  c.cur = c.cur + add
  write_window(key, c)
end

-- Adds `delta` to the slot holding window `reserved` (current or previous), never below 0. When
-- that window is gone, an increase is charged to the current window and a decrease dropped.
-- The stored hash is not rotated first: a stored window that is stale (`w == reserved + 1` while
-- Redis is already further on) is still adjusted, which is harmless because the next rotation
-- forgets it, exactly as `rotate` would.
local function adjust_window(key, reserved, delta)
  if delta == 0 then
    return
  end
  local h = redis.call('HMGET', key, 'w', 'cur', 'prev')
  local w = tonumber(h[1])
  local field, value
  if w == reserved then
    field, value = 'cur', h[2]
  elseif w == reserved + 1 then
    field, value = 'prev', h[3]
  else
    if delta > 0 then
      add_current(key, delta)
    end
    return
  end
  redis.call('HSET', key, field, int(math.max(0, (tonumber(value) or 0) + delta)))
end

-- Adds `delta` to a UTC-day counter, never below 0.
local function adjust_day(key, delta)
  if delta == 0 then
    return
  end
  local value = math.max(0, tonumber(redis.call('GET', key) or '0') + delta)
  if value > 0 or redis.call('EXISTS', key) == 1 then
    redis.call('SET', key, int(value), 'PX', DAY_TTL_MS)
  end
end

