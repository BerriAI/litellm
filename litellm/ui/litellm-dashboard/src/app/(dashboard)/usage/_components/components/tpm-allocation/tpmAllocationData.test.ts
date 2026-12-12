import { describe, expect, it } from "vitest";
import {
  filterModelGroups,
  formatPct,
  formatTpm,
  isGroupOverAllocated,
  keyStatusBadge,
  parseQuotaInput,
  type TpmAllocationKeyEntry,
  type TpmAllocationModelGroup,
} from "./tpmAllocationData";

const makeGroup = (overrides: Partial<TpmAllocationModelGroup> = {}): TpmAllocationModelGroup => ({
  model_group: "gpt-4o",
  deployments: [],
  aliases: [],
  fallbacks: [],
  provider_tpm_quota: 1000,
  granted_key_tpm: 800,
  granted_team_tpm: 0,
  total_granted_tpm: 800,
  granted_vs_quota_pct: 80,
  peak_tpm: 500,
  median_tpm: 250,
  used_vs_quota_pct: 50,
  total_429_count: 0,
  underutilized_key_count: 0,
  keys: [],
  teams: [],
  ...overrides,
});

const makeKey = (overrides: Partial<TpmAllocationKeyEntry> = {}): TpmAllocationKeyEntry => ({
  api_key: "key-hash-1",
  key_alias: "prod-key",
  key_name: null,
  team_id: null,
  team_alias: null,
  tpm_limit: 1000,
  limit_source: "key_metadata",
  limit_key: "gpt-4o",
  bucket_note: null,
  peak_tpm: 600,
  median_tpm: 300,
  avg_tpm: 400,
  total_tokens: 1200,
  active_minutes: 3,
  peak_utilization_pct: 60,
  median_utilization_pct: 30,
  rate_limit_429_count: 0,
  is_underutilized: false,
  ...overrides,
});

describe("tpmAllocationData", () => {
  it("formats TPM values cleanly across scales", () => {
    expect(formatTpm(500)).toBe("500");
    expect(formatTpm(12500)).toBe("12.5K");
    expect(formatTpm(2_500_000)).toBe("2.50M");
    expect(formatTpm(Number.NaN)).toBe("0");
  });

  it("formats percentages and null values", () => {
    expect(formatPct(42.56)).toBe("42.6%");
    expect(formatPct(null)).toBe("—");
    expect(formatPct(undefined)).toBe("—");
  });

  it("detects over-allocated model groups only when provider quota is exceeded", () => {
    expect(isGroupOverAllocated(makeGroup({ total_granted_tpm: 1200, provider_tpm_quota: 1000 }))).toBe(true);
    expect(isGroupOverAllocated(makeGroup({ total_granted_tpm: 1000, provider_tpm_quota: 1000 }))).toBe(false);
    expect(isGroupOverAllocated(makeGroup({ total_granted_tpm: 1200, provider_tpm_quota: null }))).toBe(false);
  });

  it("assigns throttled, underutilized, and healthy badges in priority order", () => {
    expect(keyStatusBadge(makeKey({ rate_limit_429_count: 2, is_underutilized: true })).label).toBe("Throttled");
    expect(keyStatusBadge(makeKey({ rate_limit_429_count: 0, is_underutilized: true })).label).toBe("Underutilized");
    expect(keyStatusBadge(makeKey({ rate_limit_429_count: 0, is_underutilized: false })).label).toBe("Healthy");
  });

  it("filters model groups by status and search query across model, alias, key, and team", () => {
    const claudeOverrides = {
      model_group: "claude-sonnet",
      provider_tpm_quota: 500,
      total_granted_tpm: 900,
      underutilized_key_count: 2,
    };
    const claudeGroup = makeGroup(claudeOverrides);
    const groups = [
      makeGroup({
        model_group: "gpt-4o",
        total_429_count: 4,
        keys: [makeKey({ key_alias: "checkout-bot" })],
      }),
      claudeGroup,
    ];

    expect(filterModelGroups(groups, "", "throttled").map((g) => g.model_group)).toEqual(["gpt-4o"]);
    expect(filterModelGroups(groups, "", "over-allocated").map((g) => g.model_group)).toEqual(["claude-sonnet"]);
    expect(filterModelGroups(groups, "", "underutilized").map((g) => g.model_group)).toEqual(["claude-sonnet"]);
    expect(filterModelGroups(groups, "checkout", "all").map((g) => g.model_group)).toEqual(["gpt-4o"]);
  });

  it("parses provider quota input strings safely", () => {
    expect(parseQuotaInput("")).toEqual({ valid: true, value: null });
    expect(parseQuotaInput("50000")).toEqual({ valid: true, value: 50000 });
    expect(parseQuotaInput("0")).toEqual({ valid: false });
    expect(parseQuotaInput("-10")).toEqual({ valid: false });
    expect(parseQuotaInput("12.5")).toEqual({ valid: false });
  });
});
