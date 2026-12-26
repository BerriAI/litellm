import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { registerFormats } from "../formats";
import { LOCALES, resolveLanguage, supportedLanguages, type Messages } from "../languages";
import en from "./en.json";
import fr from "./fr-FR.json";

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

describe("fr-FR locale", () => {
  it("covers every English key and keeps placeholders, rich-text tags, references, and URLs", () => {
    const englishEntries = entries(en);
    const frenchEntries = entries(fr);
    const english = new Map(englishEntries);
    const french = new Map(frenchEntries);

    const missing = englishEntries.filter(([key]) => !french.has(key)).map(([key]) => key);
    const incompatible = frenchEntries.filter(([key, value]) => {
      const source = english.get(key);
      return (
        source === undefined ||
        value.trim() === "" ||
        JSON.stringify(markers(value)) !== JSON.stringify(markers(source))
      );
    });

    expect(missing).toEqual([]);
    expect(frenchEntries.length).toBe(englishEntries.length);
    expect(incompatible).toEqual([]);
  });

  it("localizes the metadata export warning without losing the redaction caveat", () => {
    expect(fr.usage.export.modal.includeMetadata).toBe("Inclure les métadonnées des clés et des utilisateurs");
    expect(fr.usage.export.modal.includeMetadataNote).toContain("tous les secrets ne peuvent pas être détectés");
  });

  it("loads through the language registry, keeps dynamic values, pluralizes in French, and falls back to English", async () => {
    expect(supportedLanguages(LOCALES)).toContain("fr-FR");
    expect(resolveLanguage("fr-FR", LOCALES)).toBe("fr-FR");
    const load = LOCALES.get("fr-FR");
    if (!load) throw new Error("fr-FR is not registered in LOCALES");
    const messages = await load();
    const instance = i18next.createInstance();
    const options = {
      lng: "fr-FR",
      fallbackLng: "en",
      resources: { en: { translation: en }, "fr-FR": { translation: messages } },
      interpolation: { escapeValue: false },
    };
    await instance.init(options);
    const formatter = instance.services.formatter;
    if (!formatter) throw new Error("i18next formatter is not initialized");
    registerFormats(formatter);

    expect(instance.t("shell.sidebarAccountMenu.language.label")).toBe("Langue");
    const date = new Date("2026-11-11T04:03:02Z");
    const dateOptions: Intl.DateTimeFormatOptions = {
      month: "short",
      day: "numeric",
      year: "numeric",
      timeZone: "UTC",
    };
    expect(instance.t("format.date", { val: date, timeZone: "UTC" })).toBe(
      new Intl.DateTimeFormat("fr-FR", dateOptions).format(date),
    );
    expect(
      instance.t("shell.sidebarAccountMenu.triggerLabel", { role: "proxy_admin", identity: "unchanged-model-123" }),
    ).toContain("unchanged-model-123");
    expect(instance.t("vectorStores.table.files.count", { count: 0 })).toBe("0 fichier");
    expect(instance.t("vectorStores.table.files.count", { count: 1 })).toBe("1 fichier");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 fichiers");

    instance.removeResourceBundle("fr-FR", "translation");
    expect(instance.t("shell.sidebarAccountMenu.logout")).toBe(en.shell.sidebarAccountMenu.logout);
  });
});
