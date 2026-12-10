"use client";

import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import LoadingScreen from "@/components/common_components/LoadingScreen";
import { useAuth } from "@/contexts/AuthContext";
import { browserLanguageStore, LOCALES, resolveLanguage } from "./languages";
import { getUserLanguage, saveUserLanguage } from "./userLanguage";

export default function UserLanguageGate({ children }: { children: React.ReactNode }) {
  const { accessToken, passwordResetRequired } = useAuth();
  const { i18n } = useTranslation();
  const [settledToken, setSettledToken] = useState<string | null>(null);

  useEffect(() => {
    if (!accessToken || passwordResetRequired) return;
    let cancelled = false;
    const sync = async () => {
      try {
        const preference = await getUserLanguage(accessToken);
        if (cancelled) return;
        if (preference.language === null) {
          await saveUserLanguage(accessToken, resolveLanguage(browserLanguageStore.read(), LOCALES));
          return;
        }
        const language = resolveLanguage(preference.language, LOCALES);
        const load = LOCALES.get(language);
        if (load) i18n.addResourceBundle(language, "translation", await load());
        if (cancelled) return;
        await i18n.changeLanguage(language);
        if (cancelled) return;
        browserLanguageStore.write(language);
        document.documentElement.lang = language;
      } catch (error) {
        console.warn("Could not restore the account language", error);
      } finally {
        if (!cancelled) setSettledToken(accessToken);
      }
    };
    void sync();
    return () => {
      cancelled = true;
    };
  }, [accessToken, i18n, passwordResetRequired]);

  return accessToken && !passwordResetRequired && settledToken !== accessToken ? <LoadingScreen /> : children;
}
