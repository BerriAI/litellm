-- health_report: adds a batch's requests and failures to the counters of the current UTC minute,
-- for one breaker scope and optionally for one organization's bucket of it. Counters of an
-- earlier minute are replaced, so a stored minute is always "this minute" (domain
-- `MinuteStats`). Every value stays below 2^53, so Lua doubles are exact.
--
-- KEYS: scope [, org] [, deployment]: the breaker scope, its organization bucket, and the whole
-- deployment when the scope is one captured model of it (capacity counts the deployment).
-- ARGV: requests, failures, tokens.
-- Reply: {now ms, total requests, total failures [, org requests, org failures]}.
local MINUTE_MS = 60000
local TTL_MS = 120000
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local minute = math.floor(now / MINUTE_MS)

local function int(x)
  return string.format('%.0f', x)
end

local function add(key)
  local h = redis.call('HMGET', key, 'm', 'req', 'fail', 'tok')
  local req, fail, tok = 0, 0, 0
  if tonumber(h[1]) == minute then
    req, fail, tok = tonumber(h[2]) or 0, tonumber(h[3]) or 0, tonumber(h[4]) or 0
  end
  req = req + tonumber(ARGV[1])
  fail = fail + tonumber(ARGV[2])
  tok = tok + tonumber(ARGV[3])
  redis.call('HSET', key, 'm', int(minute), 'req', int(req), 'fail', int(fail), 'tok', int(tok))
  redis.call('PEXPIRE', key, TTL_MS)
  return req, fail
end

local reply = {now}
for i = 1, #KEYS do
  local req, fail = add(KEYS[i])
  reply[#reply + 1] = req
  reply[#reply + 1] = fail
end
return reply
