import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { registerFormats } from "../formats";
import { LOCALES, resolveLanguage, supportedLanguages, type Messages } from "../languages";
import en from "./en.json";
import ptBR from "./pt-BR.json";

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

// Portuguese has a "many" plural category (e.g. 1000000) that English does not,
// so a `_many` key is checked against the English `_other` form.
const englishSourceKey = (key: string) => {
  const many = key.match(/^(.*)_many$/);
  return many ? `${many[1]}_other` : key;
};

const createInstance = async (messages: Messages) => {
  const instance = i18next.createInstance();
  const options = {
    lng: "pt-BR",
    fallbackLng: "en",
    resources: { en: { translation: en }, "pt-BR": { translation: messages } },
    interpolation: { escapeValue: false },
  };
  await instance.init(options);
  return instance;
};

describe("pt-BR locale", () => {
  it("only uses English keys and keeps their placeholders, rich-text tags, references, and URLs", () => {
    const english = new Map(entries(en));
    const incompatible = entries(ptBR).filter(([key, value]) => {
      const source = english.get(englishSourceKey(key));
      return (
        source === undefined ||
        value.trim() === "" ||
        JSON.stringify(markers(value)) !== JSON.stringify(markers(source))
      );
    });
    expect(entries(ptBR).length).toBeGreaterThan(0);
    expect(incompatible).toEqual([]);
  });

  it("has a many form next to every other form", () => {
    const keys = new Set(entries(ptBR).map(([key]) => key));
    const missingMany = [...keys].filter((key) => key.endsWith("_other") && !keys.has(key.replace(/_other$/, "_many")));
    expect(missingMany).toEqual([]);
  });

  it("localizes the metadata export warning without losing the redaction caveat", () => {
    expect(ptBR.usage.export.modal.includeMetadata).toBe("Incluir metadados de chaves e usuários");
    expect(ptBR.usage.export.modal.includeMetadataNote).toContain("nem todo segredo pode ser detectado");
  });

  it("loads through the language registry, keeps dynamic values and falls back to English for missing keys", async () => {
    expect(supportedLanguages(LOCALES)).toContain("pt-BR");
    expect(resolveLanguage("pt-BR", LOCALES)).toBe("pt-BR");
    const load = LOCALES.get("pt-BR");
    if (!load) throw new Error("pt-BR is not registered in LOCALES");
    const instance = await createInstance(await load());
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
      new Intl.DateTimeFormat("pt-BR", dateOptions).format(date),
    );
    expect(
      instance.t("shell.sidebarAccountMenu.triggerLabel", { role: "proxy_admin", identity: "unchanged-model-123" }),
    ).toContain("unchanged-model-123");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 arquivos");
    instance.removeResourceBundle("pt-BR", "translation");
    expect(instance.t("shell.sidebarAccountMenu.logout")).toBe(en.shell.sidebarAccountMenu.logout);
  });

  it("uses Portuguese plural forms, including the many category", async () => {
    const instance = await createInstance(ptBR);
    expect(instance.t("vectorStores.table.files.count", { count: 1 })).toBe("1 arquivo");
    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 arquivos");
    expect(instance.t("vectorStores.table.files.count", { count: 1_000_000 })).toBe("1000000 arquivos");
    expect(instance.t("workflows.drawer.eventCount", { count: 1_000_000 })).toBe("1000000 eventos");
  });
});
