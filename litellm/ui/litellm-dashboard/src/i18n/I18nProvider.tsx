"use client";

import { DirectionProvider } from "@base-ui/react/direction-provider";
import type { i18n as I18n } from "i18next";
import { useEffect, useState, useSyncExternalStore } from "react";
import { I18nextProvider } from "react-i18next";

import LoadingScreen from "@/components/common_components/LoadingScreen";

import i18n from "./i18n";
import { DEFAULT_LANGUAGE } from "./defaultLanguage";
import { browserLanguageStore, LanguageStore, Locales, LOCALES, resolveLanguage } from "./languages";

type LanguageGateProps = {
  i18n: I18n;
  locales: Locales;
  store: LanguageStore;
  children: React.ReactNode;
};

const neverChanges = () => () => undefined;

export function LanguageGate({ i18n, locales, store, children }: LanguageGateProps) {
  const language = useSyncExternalStore(
    neverChanges,
    () => resolveLanguage(store.read(), locales),
    () => DEFAULT_LANGUAGE,
  );
  const [settled, setSettled] = useState(DEFAULT_LANGUAGE);

  useEffect(() => {
    const load = locales.get(language);
    if (!load) {
      document.documentElement.lang = DEFAULT_LANGUAGE;
      document.documentElement.dir = "ltr";
      return;
    }
    load()
      .then((messages) => {
        i18n.addResourceBundle(language, "translation", messages);
        return i18n.changeLanguage(language);
      })
      .then(() => {
        document.documentElement.lang = language;
        document.documentElement.dir = i18n.dir(language);
      })
      .catch((error: unknown) => console.warn(`Couldn't load the "${language}" translations`, error))
      .finally(() => setSettled(language));
  }, [i18n, language, locales]);

  return (
    <DirectionProvider direction={i18n.dir(i18n.language)}>
      {language === settled ? children : <LoadingScreen />}
    </DirectionProvider>
  );
}

export default function I18nProvider({ children }: { children: React.ReactNode }) {
  return (
    <I18nextProvider i18n={i18n}>
      <LanguageGate i18n={i18n} locales={LOCALES} store={browserLanguageStore}>
        {children}
      </LanguageGate>
    </I18nextProvider>
  );
}
