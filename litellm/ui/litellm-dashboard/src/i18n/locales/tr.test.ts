import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { registerFormats } from "../formats";
import { LOCALES, resolveLanguage, supportedLanguages, type Messages } from "../languages";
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
  urls: (value.match(/https?:\/\/[\w][^\s<>"\]}()]+/g) ?? []).sort(),
});

describe("tr locale", () => {
  it("only uses English keys and keeps their placeholders, rich-text tags, references, and URLs", () => {
    const englishEntries = entries(en);
    const translatedEntries = entries(tr);
    const english = new Map(englishEntries);
    const translatedKeys = new Set(translatedEntries.map(([key]) => key));
    const missing = englishEntries.map(([key]) => key).filter((key) => !translatedKeys.has(key));
    const incompatible = translatedEntries.filter(([key, value]) => {
      const source = english.get(key);
      return (
        source === undefined ||
        value.trim() === "" ||
        JSON.stringify(markers(value)) !== JSON.stringify(markers(source))
      );
    });
    expect(translatedEntries.length).toBeGreaterThan(0);
    expect(missing).toEqual([]);
    expect(incompatible).toEqual([]);
  });

  it("localizes the metadata export warning without losing the redaction caveat", () => {
    expect(tr.usage.export.modal.includeMetadata).toBe("Anahtar ve kullanıcı meta verilerini dahil et");
    expect(tr.usage.export.modal.includeMetadataNote).toContain("her gizli anahtar yakalanamayabilir");
  });

  it("loads through the language registry, keeps dynamic values and falls back to English for missing keys", async () => {
    expect(supportedLanguages(LOCALES)).toContain("tr");
    expect(resolveLanguage("tr", LOCALES)).toBe("tr");
    const load = LOCALES.get("tr");
    if (!load) throw new Error("tr is not registered in LOCALES");
    const messages = await load();
    const instance = i18next.createInstance();
    const options = {
      lng: "tr",
      fallbackLng: "en",
      resources: { en: { translation: en }, tr: { translation: messages } },
      interpolation: { escapeValue: false },
    };
    await instance.init(options);
    const formatter = instance.services.formatter;
    if (!formatter) throw new Error("i18next formatter is not initialized");
    registerFormats(formatter);
    expect(instance.t("shell.sidebarAccountMenu.language.label")).toBe("Dil");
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
    expect(
      instance.t("shell.sidebarAccountMenu.triggerLabel", { role: "proxy_admin", identity: "unchanged-model-123" }),
    ).toContain("unchanged-model-123");
    expect(instance.t("vectorStores.table.files.count", { count: 1 })).toBe("1 dosya");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 dosya");
    instance.removeResourceBundle("tr", "translation");
    expect(instance.t("shell.sidebarAccountMenu.logout")).toBe(en.shell.sidebarAccountMenu.logout);
  });

  it("resolves the customer organization terms", async () => {
    const instance = i18next.createInstance();
    const options = {
      lng: "tr",
      fallbackLng: "en",
      resources: { en: { translation: en }, tr: { translation: tr } },
      interpolation: { escapeValue: false },
    };
    await instance.init(options);
    expect(instance.t("chat.connectFlowBanner.unscoped.description", { client: "Test Client" })).toContain(
      "Test Client, açık olan her sunucuya erişir.",
    );
    expect(instance.t("customerPortal.list.columns.customer")).toBe("Müşteri kuruluşu");
    expect(instance.t("customerPortal.list.description")).toBe(
      "Müşteri kuruluşlarını yönetin ve kullanımlarını inceleyin.",
    );
    expect(instance.t("apps.groups.title")).toBe("Uygulama grupları");
    expect(instance.t("customerPortal.createDialog.submit")).toBe("Müşteri oluştur");
  });
});
