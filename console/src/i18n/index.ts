import i18next from 'i18next';
import { initReactI18next } from 'react-i18next';

import en from './locales/en.json';

export const resources = { en: { translation: en } } as const;

/** Starts i18n. In `strict` mode (tests) a missing key throws instead of showing the key. */
export async function initI18n(language = 'en', strict = false): Promise<typeof i18next> {
  const known = Object.keys(resources);
  await i18next.use(initReactI18next).init({
    resources,
    lng: known.includes(language) ? language : 'en',
    fallbackLng: 'en',
    interpolation: { escapeValue: false },
    parseMissingKeyHandler: (key: string) => {
      if (strict) throw new Error(`missing i18n key: ${key}`);
      return key;
    },
  });
  return i18next;
}
