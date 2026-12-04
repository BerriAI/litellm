-- cache flush: removes the entries of one namespace, a bounded slice per call.
-- KEYS: an anchor key sharing the hash tag of the namespace (never touched).
-- ARGV: cursor, glob of the namespace's keys, SCAN count, most SCAN steps this call.
-- Reply: {next cursor, entries removed}. A next cursor of '0' means the namespace is done.
local cursor = ARGV[1]
local removed = 0
local steps = tonumber(ARGV[4])
repeat
  local reply = redis.call('SCAN', cursor, 'MATCH', ARGV[2], 'COUNT', ARGV[3])
  cursor = reply[1]
  for _, key in ipairs(reply[2]) do
    removed = removed + redis.call('UNLINK', key)
  end
  steps = steps - 1
until cursor == '0' or steps <= 0
return {cursor, removed}
