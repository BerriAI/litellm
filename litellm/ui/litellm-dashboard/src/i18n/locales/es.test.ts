import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { registerFormats } from "../formats";
import { LOCALES, resolveLanguage, supportedLanguages, type Messages } from "../languages";
import en from "./en.json";
import es from "./es.json";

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
  urls: (value.match(/https?:\/\/[\w][^\s<>"\]()「」＂，。；、“”（）]+/g) ?? []).sort(),
});

describe("es locale", () => {
  it("only uses English keys and keeps their placeholders, rich-text tags, references, and URLs", () => {
    const english = new Map(entries(en));
    const incompatible = entries(es).filter(([key, value]) => {
      const source = english.get(key);
      return (
        source === undefined ||
        value.trim() === "" ||
        JSON.stringify(markers(value)) !== JSON.stringify(markers(source))
      );
    });
    expect(entries(es).length).toBeGreaterThan(0);
    expect(incompatible).toEqual([]);
  });

  it("localizes the metadata export warning without losing the redaction caveat", () => {
    expect(es.usage.export.modal.includeMetadata).toBe("Incluir metadatos de la clave y del usuario");
    expect(es.usage.export.modal.includeMetadataNote).toContain("no es posible detectar todos los secretos");
  });

  it("loads through the language registry, keeps dynamic values and falls back to English for missing keys", async () => {
    expect(supportedLanguages(LOCALES)).toContain("es");
    expect(resolveLanguage("es", LOCALES)).toBe("es");
    const load = LOCALES.get("es");
    if (!load) throw new Error("es is not registered in LOCALES");
    const messages = await load();
    const instance = i18next.createInstance();
    const options = {
      lng: "es",
      fallbackLng: "en",
      resources: { en: { translation: en }, es: { translation: messages } },
      interpolation: { escapeValue: false },
    };
    await instance.init(options);
    const formatter = instance.services.formatter;
    if (!formatter) throw new Error("i18next formatter is not initialized");
    registerFormats(formatter);
    expect(instance.t("shell.sidebarAccountMenu.language.label")).toBe("Idioma");
    const date = new Date("2026-11-11T04:03:02Z");
    const dateOptions: Intl.DateTimeFormatOptions = {
      month: "short",
      day: "numeric",
      year: "numeric",
      timeZone: "UTC",
    };
    expect(instance.t("format.date", { val: date, timeZone: "UTC" })).toBe(
      new Intl.DateTimeFormat("es", dateOptions).format(date),
    );
    expect(
      instance.t("shell.sidebarAccountMenu.triggerLabel", { role: "proxy_admin", identity: "unchanged-model-123" }),
    ).toContain("unchanged-model-123");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 archivos");
    instance.removeResourceBundle("es", "translation");
    expect(instance.t("shell.sidebarAccountMenu.logout")).toBe(en.shell.sidebarAccountMenu.logout);
  });
});
