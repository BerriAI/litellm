-- scope_admit: one limit scope, atomically (design §8.2, plan D12/D13). Order: expired permits,
-- rpm, tpm, tpd (UTC day), priority share (only while the group is saturated), concurrency.
-- Counters are written only when every check passes, and never in precheck mode.
--
-- KEYS: rpm [, tpm, tpd day0, tpd day0+1, tpd day0+2, permits [, class rpm, class tpm]]
-- ARGV: precheck, enforce rpm/tpm, rpm limit, rpm cost, tpm limit, tpm cost, tpd limit, day0,
--       max concurrency, take permit, token, permit ttl ms, rpm saturation bound, class rpm
--       limit, tpm saturation bound, class tpm limit; -1 = no limit / never saturated.
-- Reply: {1, rpm w, rpm prev, rpm cur, rpm elapsed, tpm w, tpm prev, tpm cur, tpm elapsed, day,
--         permit, class rpm w, class tpm w} with the counts after admission,
--     or {0, check, prev, cur, elapsed} of the rejecting counter (1 rpm, 2 tpm, 3 tpd,
--         4 class rpm, 5 class tpm, 6 permits).
local precheck = ARGV[1] == '1'
local enforce = ARGV[2] == '1'
local rpm_limit, rpm_cost = tonumber(ARGV[3]), tonumber(ARGV[4])
local tpm_limit, tpm_cost = tonumber(ARGV[5]), tonumber(ARGV[6])
local tpd_limit, day0 = tonumber(ARGV[7]), tonumber(ARGV[8])
local max_permits, take_permit, token = tonumber(ARGV[9]), ARGV[10] == '1', ARGV[11]
local permit_ttl = tonumber(ARGV[12])
local rpm_bound, class_rpm_limit = tonumber(ARGV[13]), tonumber(ARGV[14])
local tpm_bound, class_tpm_limit = tonumber(ARGV[15]), tonumber(ARGV[16])

local scope = #KEYS >= 6
local priority = #KEYS >= 8
local now = now_ms()
local index = math.floor(now / WINDOW_MS)

if scope and not precheck then
  redis.call('ZREMRANGEBYSCORE', KEYS[6], '-inf', int(now))
end

local rpm = read_window(KEYS[1], index)
local rpm_el = elapsed_of(rpm, now)
if enforce and rpm_limit >= 0 and not admits(rpm_limit, rpm_cost, rpm, rpm_el) then
  return {0, 1, rpm.prev, rpm.cur, rpm_el}
end

local function absent()
  return {w = 0, cur = 0, prev = 0, skewed = false}
end
local tpm, tpm_el, day, day_key, tpd = absent(), 0, 0, nil, 0
local class_rpm, class_tpm = absent(), absent()
local permit = false
if scope then
  tpm = read_window(KEYS[2], index)
  tpm_el = elapsed_of(tpm, now)
  if enforce and tpm_limit >= 0 and not admits(tpm_limit, tpm_cost, tpm, tpm_el) then
    return {0, 2, tpm.prev, tpm.cur, tpm_el}
  end

  day = math.floor(now / DAY_MS)
  if day < day0 or day > day0 + 2 then
    return redis.error_reply('the UTC day is outside the given tpd keys')
  end
  day_key = KEYS[3 + day - day0]
  tpd = tonumber(redis.call('GET', day_key) or '0')
  if tpd_limit >= 0 and not admits_fixed(tpd_limit, tpm_cost, tpd) then
    return {0, 3, 0, tpd, now - day * DAY_MS}
  end

  if priority then
    class_rpm = read_window(KEYS[7], index)
    class_tpm = read_window(KEYS[8], index)
    local class_rpm_el = elapsed_of(class_rpm, now)
    local class_tpm_el = elapsed_of(class_tpm, now)
    if rpm_bound >= 0 and estimate_scaled(rpm, rpm_el) >= rpm_bound
        and not admits(class_rpm_limit, rpm_cost, class_rpm, class_rpm_el) then
      return {0, 4, class_rpm.prev, class_rpm.cur, class_rpm_el}
    end
    if tpm_bound >= 0 and estimate_scaled(tpm, tpm_el) >= tpm_bound
        and not admits(class_tpm_limit, tpm_cost, class_tpm, class_tpm_el) then
      return {0, 5, class_tpm.prev, class_tpm.cur, class_tpm_el}
    end
  end

  if take_permit and max_permits >= 0 then
    local held = redis.call('ZCOUNT', KEYS[6], '(' .. int(now), '+inf')
    if max_permits == 0 or held >= max_permits then
      return {0, 6, 0, held, 0}
    end
    permit = not precheck
  end
end

rpm.cur = rpm.cur + rpm_cost
tpm.cur = tpm.cur + tpm_cost
tpd = tpd + tpm_cost
class_rpm.cur = class_rpm.cur + rpm_cost
class_tpm.cur = class_tpm.cur + tpm_cost
if not precheck then
  write_window(KEYS[1], rpm)
  if scope then
    write_window(KEYS[2], tpm)
    redis.call('SET', day_key, int(tpd), 'PX', DAY_TTL_MS)
    if permit then
      redis.call('ZADD', KEYS[6], int(now + permit_ttl), token)
      if redis.call('PTTL', KEYS[6]) < permit_ttl then
        redis.call('PEXPIRE', KEYS[6], permit_ttl)
      end
    end
    if priority then
      write_window(KEYS[7], class_rpm)
      write_window(KEYS[8], class_tpm)
    end
  end
end
return {1, rpm.w, rpm.prev, rpm.cur, rpm_el, tpm.w, tpm.prev, tpm.cur, tpm_el, day,
  permit and 1 or 0, class_rpm.w, class_tpm.w}
