-- scope_compensate: rolls back what scope_admit wrote for one request (design §8.2, A.3.3.1
-- D-C2): its costs leave the windows and the day they were counted in, and its permit is removed.
--
-- KEYS: rpm, tpm, tpd day, permits [, class rpm, class tpm]
-- ARGV: rpm window, rpm cost, tpm window, tpm cost, token ('' = no permit)
--       [, class rpm window, class tpm window]
local rpm_cost, tpm_cost = tonumber(ARGV[2]), tonumber(ARGV[4])
adjust_window(KEYS[1], tonumber(ARGV[1]), -rpm_cost)
adjust_window(KEYS[2], tonumber(ARGV[3]), -tpm_cost)
adjust_day(KEYS[3], -tpm_cost)
if ARGV[5] ~= '' then
  redis.call('ZREM', KEYS[4], ARGV[5])
end
if #KEYS >= 6 then
  adjust_window(KEYS[5], tonumber(ARGV[6]), -rpm_cost)
  adjust_window(KEYS[6], tonumber(ARGV[7]), -tpm_cost)
end
return 1
