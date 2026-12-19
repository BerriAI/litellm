import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { registerFormats } from "../formats";
import { LOCALES, resolveLanguage, type Messages } from "../languages";
import en from "./en.json";
import tr from "./tr.json";

function entries(messages: Messages, prefix = ""): readonly (readonly [string, string])[] {
  return Object.entries(messages).flatMap(([key, value]) => {
    const fullKey = prefix ? `${prefix}.${key}` : key;
    return typeof value === "string" ? [[fullKey, value] as const] : entries(value, fullKey);
  });
}

const markers = (value: string) => ({
  placeholders: [...value.matchAll(/\{\{([^}]+)\}\}/g)].map((match) => match[1]).sort(),
  tags: [...value.matchAll(/<\/?[\w-]+[^>]*>/g)].map((match) => match[0]).sort(),
  references: [...value.matchAll(/\$t\(([^)]+)\)/g)].map((match) => match[1]).sort(),
  urls: (value.match(/https?:\/\/[\w][^\s<>"\]}()「」＂，。；、“”（）]+/g) ?? []).sort(),
});

describe("Turkish locale", () => {
  it("covers every English key without changing placeholders, rich text, references, or URLs", () => {
    const english = new Map(entries(en));
    const turkish = new Map(entries(tr));
    expect([...turkish.keys()].sort()).toEqual([...english.keys()].sort());

    const incompatible = [...english].filter(([key, source]) => {
      const translated = turkish.get(key);
      return (
        translated === undefined ||
        translated.trim() === "" ||
        JSON.stringify(markers(translated)) !== JSON.stringify(markers(source))
      );
    });
    expect(incompatible).toEqual([]);
  });

  it("uses Turkish labels, plural counts, and date formatting without changing interpolated values", async () => {
    const load = LOCALES.get("tr");
    if (!load) throw new Error("Turkish is not registered");
    expect(resolveLanguage("tr", LOCALES)).toBe("tr");

    const instance = i18next.createInstance();
    const options = {
      lng: "tr",
      fallbackLng: "en",
      resources: { en: { translation: en }, tr: { translation: await load() } },
      interpolation: { escapeValue: false },
    };
    await instance.init(options);
    const formatter = instance.services.formatter;
    if (!formatter) throw new Error("i18next formatter is not initialized");
    registerFormats(formatter);

    expect(instance.t("shell.sidebarAccountMenu.language.label")).toBe("Dil");
    expect(instance.t("shell.sidebarAccountMenu.logout")).toBe("Oturumu kapat");
    expect(instance.t("vectorStores.table.files.count", { count: 1 })).toBe("1 dosya");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 dosya");
    expect(
      instance.t("shell.sidebarAccountMenu.triggerLabel", {
        role: "proxy_admin",
        identity: "example-model-123",
      }),
    ).toContain("example-model-123");

    const date = new Date("2026-11-11T04:03:02Z");
    const dateOptions: Intl.DateTimeFormatOptions = {
      month: "short",
      day: "numeric",
      year: "numeric",
      timeZone: "UTC",
    };
    expect(instance.t("format.date", { val: date, timeZone: "UTC" })).toBe(
      new Intl.DateTimeFormat("tr", dateOptions).format(date),
    );
  });
});
