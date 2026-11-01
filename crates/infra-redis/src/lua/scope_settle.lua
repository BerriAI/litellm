-- scope_settle: applies the token settlement of one scope (design §8.2). Rust decides the target
-- with domain `settle_delta` / `settle_daily`; this script only applies it atomically.
--
-- KEYS: tpm, tpd reserved day, tpd today [, class tpm]
-- ARGV: window op, reserved window, window amount, day op, day amount;
--       op 0 = nothing, 1 = signed delta to the reserved window/day, 2 = add to the current one.
local window_op, reserved, window_amount = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3])
local day_op, day_amount = ARGV[4], tonumber(ARGV[5])

local function settle_window(key)
  if window_op == '1' then
    adjust_window(key, reserved, window_amount)
  elseif window_op == '2' then
    add_current(key, window_amount)
  end
end

settle_window(KEYS[1])
if #KEYS >= 4 then
  settle_window(KEYS[4])
end
if day_op == '1' then
  adjust_day(KEYS[2], day_amount)
elseif day_op == '2' then
  adjust_day(KEYS[3], day_amount)
end
return 1
