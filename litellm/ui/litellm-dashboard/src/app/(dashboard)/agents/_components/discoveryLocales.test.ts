import { describe, expect, it } from "vitest";
import en from "@/i18n/locales/en.json";
import zhCN from "@/i18n/locales/zh-CN.json";
import type { Registration, Source } from "./discoveryTypes";

const stale: Record<NonNullable<Source["stale"]>, true> = {
  stopped: true,
  paused: true,
  retired: true,
  never_scanned: true,
  failed: true,
  cancelled: true,
  overdue: true,
  awaiting_resume: true,
};
const failure: Record<NonNullable<Source["error"]>, true> = {
  denied: true,
  throttled: true,
  timeout: true,
  invalid: true,
  scope: true,
  limit: true,
  crash: true,
  internal: true,
  transient: true,
};
const reason: Record<NonNullable<Registration["reason"]>, true> = {
  lookup_unavailable: true,
  unresolved_registration: true,
  stale_source: true,
};

describe("discovery wording", () => {
  it("has the same discovery keys in both languages", () => {
    const keys = (node: object, path = ""): string[] =>
      Object.entries(node).flatMap(([key, value]) =>
        typeof value === "string" ? [path + key] : keys(value, `${path}${key}.`),
      );
    expect(keys(zhCN.agents.discovery).sort()).toEqual(keys(en.agents.discovery).sort());
  });

  it("words every stale value, failure and reason", () => {
    const { discovery } = en.agents;
    expect(Object.keys(discovery.stale).sort()).toEqual(Object.keys(stale).sort());
    expect(Object.keys(discovery.failure).sort()).toEqual(Object.keys(failure).sort());
    expect(Object.keys(discovery.reason).sort()).toEqual(Object.keys(reason).sort());
  });
});
