import { useTranslation } from 'react-i18next';

/** First stop of the tab order: jumps past the navigation and puts focus on `main`. */
export function SkipLink() {
  const { t } = useTranslation();
  return (
    <a
      href="#main"
      onClick={(event) => {
        event.preventDefault();
        document.getElementById('main')?.focus();
      }}
    >
      {t('shell.skipToMain')}
    </a>
  );
}
