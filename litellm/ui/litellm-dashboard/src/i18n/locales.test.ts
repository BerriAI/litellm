import { describe, expect, it } from "vitest";

import i18n from "./i18n";
import en from "./locales/en.json";
import fa from "./locales/fa.json";

type Messages = { readonly [key: string]: string | Messages };

const isGroup = (value: unknown): value is Messages =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const leaves = (node: Messages, prefix: string): ReadonlyArray<readonly [string, unknown]> =>
  Object.entries(node).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key;
    return isGroup(value) ? leaves(value, path) : [[path, value] as const];
  });

const pluralCounterpart = (key: string): string | null => {
  if (key.endsWith("_one")) return `${key.slice(0, -"_one".length)}_other`;
  if (key.endsWith("_other")) return `${key.slice(0, -"_other".length)}_one`;
  return null;
};

const entries = leaves(en, "");
const keys = new Set(entries.map(([key]) => key));

describe("en.json", () => {
  it("has a non-empty string at every leaf", () => {
    expect(entries.length).toBeGreaterThan(0);
    expect(entries.filter(([, value]) => typeof value !== "string" || value === "").map(([key]) => key)).toEqual([]);
  });

  it("only uses placeholders named like identifiers, with an optional lowercase format", () => {
    expect(entries.some(([, value]) => String(value).includes("{{"))).toBe(true);
    const malformed = entries.filter(([, value]) => {
      const text = String(value);
      const wellFormed = text.match(/\{\{[A-Za-z_][A-Za-z0-9_]*(?:, [a-z]+)?\}\}/g)?.length ?? 0;
      return text.split("{{").length - 1 !== wellFormed || text.split("}}").length - 1 !== wellFormed;
    });
    expect(malformed.map(([key]) => key)).toEqual([]);
  });

  it("pairs every _one key with an _other key and back", () => {
    expect([...keys].some((key) => pluralCounterpart(key) !== null)).toBe(true);
    const unpaired = [...keys].filter((key) => {
      const counterpart = pluralCounterpart(key);
      return counterpart !== null && !keys.has(counterpart);
    });
    expect(unpaired).toEqual([]);
  });

  it("is what the i18n instance resolves keys from", () => {
    expect(i18n.t("workflows.drawer.eventCount", { count: 2 })).toBe("2 events");
  });
});

describe("Persian dashboard messages", () => {
  it("uses the reviewed wording for shared labels, limits, and irreversible actions", () => {
    const persian = new Map(leaves(fa, ""));
    const terminology = new Map([
      ["Agent", "عامل"],
      ["Agents", "عامل‌ها"],
      ["Guardrail", "محافظ"],
      ["Guardrails", "محافظ‌ها"],
      ["Beta", "آزمایشی"],
      ["Prompt", "پرامپت"],
      ["Cache", "کش"],
      ["Unlimited", "نامحدود"],
      ["This action cannot be undone.", "این کار قابل بازگشت نیست."],
    ]);

    const mismatches = entries.filter(([key, source]) => {
      const expected = terminology.get(String(source));
      return expected !== undefined && persian.get(key) !== expected;
    });

    expect(mismatches.map(([key]) => key)).toEqual([]);
  });

  it("provides a nonempty message for every English key and preserves its formatting markers", () => {
    const persian = new Map(leaves(fa, ""));
    const markers = (message: string) =>
      (
        message.match(
          /\{\{[^{}]+\}\}|\$t\([^()]+\)|<\/?[\w-]+[^>]*>|https?:\/\/[^\s<>"\])}]+|`[^`]+`|[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}/g,
        ) ?? []
      ).sort();

    expect([...persian.keys()].sort()).toEqual([...keys].sort());
    const incompatible = entries.filter(([key, source]) => {
      const target = persian.get(key);
      return (
        typeof target !== "string" ||
        target.trim() === "" ||
        JSON.stringify(markers(target)) !== JSON.stringify(markers(String(source)))
      );
    });
    expect(incompatible.map(([key]) => key)).toEqual([]);
  });
});
