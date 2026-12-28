import { describe, expect, it } from "vitest";
import en from "@/i18n/locales/en.json";
import zhCN from "@/i18n/locales/zh-CN.json";
import type { Source } from "./discoveryTypes";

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
describe("discovery wording", () => {
  it("has the same discovery keys in both languages", () => {
    const keys = (node: object, path = ""): string[] =>
      Object.entries(node).flatMap(([key, value]) =>
        typeof value === "string" ? [path + key] : keys(value, `${path}${key}.`),
      );
    expect(keys(zhCN.agents.discovery).sort()).toEqual(keys(en.agents.discovery).sort());
  });

  it("words every failure", () => {
    expect(Object.keys(en.agents.discovery.failure).sort()).toEqual(Object.keys(failure).sort());
  });
});
