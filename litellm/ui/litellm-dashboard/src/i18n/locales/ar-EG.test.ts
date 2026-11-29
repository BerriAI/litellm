import i18next from "i18next";
import { describe, expect, it } from "vitest";

import { LOCALES, type Messages } from "../languages";
import ar from "./ar-EG.json";
import en from "./en.json";

function entries(messages: Messages, prefix = ""): ReadonlyArray<readonly [string, string]> {
  return Object.entries(messages).flatMap(([key, value]) => {
    const path = prefix ? [prefix, key].join(".") : key;
    return typeof value === "string" ? [[path, value] as const] : entries(value, path);
  });
}

const markers = (value: string) =>
  (
    value.match(/\{\{[^}]+\}\}|\$t\([^)]+\)|<\/?[\w-]+[^>]*>|https?:\/\/[\w][^\s<>"\]}()「」＂，。；、“”（）،؛؟]+/g) ??
    []
  ).sort();

describe("Egyptian Arabic locale", () => {
  it("only uses dashboard keys and keeps their runtime markers", () => {
    const english = new Map(entries(en));
    const arabic = entries(ar);
    const incompatible = arabic.filter(([key, value]) => {
      const source = english.get(key) ?? english.get(key.replace(/_(zero|two|few|many)$/, "_other"));
      return (
        source === undefined ||
        value.trim() === "" ||
        JSON.stringify(markers(value)) !== JSON.stringify(markers(source))
      );
    });

    expect(arabic.length).toBeGreaterThan(0);
    expect(incompatible).toEqual([]);
  });

  it("loads the right Egyptian Arabic plural and interpolates the file count", async () => {
    const load = LOCALES.get("ar-EG");
    if (!load) throw new Error("Egyptian Arabic is not registered");
    const instance = i18next.createInstance();
    await instance.init({
      lng: "ar-EG",
      fallbackLng: "en",
      resources: { en: { translation: en }, "ar-EG": { translation: await load() } },
    });

    expect(instance.t("vectorStores.table.files.count", { count: 2 })).toBe("2 ملفين");
    expect(instance.t("vectorStores.table.files.count", { count: 3 })).toBe("3 ملفات");
    expect(instance.t("vectorStores.table.files.count", { count: 11 })).toBe("11 ملف");
  });
});
