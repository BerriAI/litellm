import { useTranslation } from 'react-i18next';

/** A page the gateway does not build (telemetry, moyai: 不适用, appendix A.4; user ruling 96): a
 * fixed notice that calls no API. The navigation keeps hiding it (the flags are hard-false). */
export function FlagPage({ id, fn }: { id: string; fn: string }) {
  const { t } = useTranslation();
  return (
    <>
      <h1>{t(`nav.${id}`)}</h1>
      <section aria-labelledby={`${id}-${fn}`}>
        <h2 id={`${id}-${fn}`}>{t(`pages.${id}.${fn}`)}</h2>
        <p>{t('kit.notApplicable')}</p>
      </section>
    </>
  );
}
