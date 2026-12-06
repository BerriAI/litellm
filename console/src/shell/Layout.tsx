import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Outlet, useOutletContext } from 'react-router-dom';

import { useAuth, useMe } from '../auth/AuthProvider';
import { Text } from '../components/Text';
import { getFullUiConfig, navigationOf, pageOpens } from '../pages/custom/uiConfig';
import type { UiConfigState } from '../pages/custom/uiConfig';
import { ErrorBoundary } from './ErrorBoundary';
import { LicenseBanner } from './LicenseBanner';
import { Nav } from './Nav';
import { SkipLink } from './SkipLink';

/** The frame of every signed-in page: skip link, logo, navigation, the gateway's banner, one
 * `main` landmark. The public UI config it reads once is handed to the navigation and to the page
 * gate. */
export function Layout() {
  const { t } = useTranslation();
  const { signOut } = useAuth();
  const [config, setConfig] = useState<UiConfigState>(undefined);

  useEffect(() => {
    let live = true;
    getFullUiConfig()
      .then((reply) => {
        if (live) setConfig(reply.data);
      })
      .catch(() => {
        if (live) setConfig('failed');
      });
    return () => {
      live = false;
    };
  }, []);

  const brand = typeof config === 'object' ? config.brand : undefined;
  return (
    <>
      <SkipLink />
      <header>
        {brand?.logo_url ? <img src={brand.logo_url} alt={t('shell.logo')} /> : null}
        <Nav config={config} />
        <button type="button" onClick={() => void signOut()}>
          {t('shell.signOut')}
        </button>
      </header>
      {brand?.banner ? (
        <p role="note">
          <Text>{brand.banner}</Text>
        </p>
      ) : null}
      <LicenseBanner />
      <main id="main" tabIndex={-1}>
        <ErrorBoundary>
          <Outlet context={config} />
        </ErrorBoundary>
      </main>
    </>
  );
}

/** Opens page `id` only when the gateway's `page_access` setting lets the caller open it. This
 * only shapes what the console shows: every call the page makes is still authorized by the server
 * on its own permission (design §8.25.1). Until the setting is known, or when it cannot be read,
 * a caller it binds gets no page (fail closed). */
export function PageGate({ id, children }: { id: string; children: ReactNode }) {
  const { t } = useTranslation();
  const { can } = useMe();
  const config = useOutletContext<UiConfigState>();
  if (pageOpens(navigationOf(config), can, id)) return children;
  if (config === undefined) return <p role="status">{t('shell.loading')}</p>;
  if (config === 'failed') return <p role="alert">{t('shell.failed')}</p>;
  return <p role="alert">{t('shell.pageClosed')}</p>;
}
