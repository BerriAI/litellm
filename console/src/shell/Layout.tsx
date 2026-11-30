import { useTranslation } from 'react-i18next';
import { Outlet } from 'react-router-dom';

import { useAuth } from '../auth/AuthProvider';
import { ErrorBoundary } from './ErrorBoundary';
import { LicenseBanner } from './LicenseBanner';
import { Nav } from './Nav';
import { SkipLink } from './SkipLink';

/** The frame of every signed-in page: skip link, navigation, one `main` landmark. */
export function Layout() {
  const { t } = useTranslation();
  const { signOut } = useAuth();
  return (
    <>
      <SkipLink />
      <header>
        <Nav />
        <button type="button" onClick={() => void signOut()}>
          {t('shell.signOut')}
        </button>
      </header>
      <LicenseBanner />
      <main id="main" tabIndex={-1}>
        <ErrorBoundary>
          <Outlet />
        </ErrorBoundary>
      </main>
    </>
  );
}
