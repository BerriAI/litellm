import { useTranslation } from 'react-i18next';
import { Navigate, Route, Routes, useLocation, useSearchParams } from 'react-router-dom';

import { useAuth, useMe } from './auth/AuthProvider';
import { loginPath } from './auth/session';
import { Aria } from './aria/Aria';
import { Layout, PageGate } from './shell/Layout';
import { Login } from './shell/Login';
import { pageElement } from './pages/registry';
import { landingPath, pages, publicPageIds } from './routes';
import { legacyPageRedirect } from './routes/legacy';

function PageStub({ id }: { id: string }) {
  const { t } = useTranslation();
  return <h1>{t(`nav.${id}`)}</h1>;
}

function Landing() {
  const { can, me } = useMe();
  const [params] = useSearchParams();
  return <Navigate to={legacyPageRedirect(params) ?? landingPath(can, me?.navigation)} replace />;
}

function Protected() {
  const { t } = useTranslation();
  const { status } = useAuth();
  const location = useLocation();
  if (status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (status === 'error') return <p role="alert">{t('shell.failed')}</p>;
  if (status === 'anonymous') {
    return <Navigate to={loginPath(`${location.pathname}${location.search}`)} replace />;
  }
  return (
    <>
      <Layout />
      <Aria />
    </>
  );
}

export function App() {
  const { t } = useTranslation();
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      {pages
        .filter((page) => publicPageIds.has(page.id))
        .map((page) => (
          <Route
            key={page.id}
            path={page.path}
            element={
              <main id="main" tabIndex={-1}>
                {pageElement(page) ?? <PageStub id={page.id} />}
              </main>
            }
          />
        ))}
      <Route element={<Protected />}>
        <Route index element={<Landing />} />
        {pages
          .filter((page) => page.id !== 'login' && !publicPageIds.has(page.id))
          .map((page) => (
            <Route
              key={page.id}
              path={page.path}
              element={<PageGate id={page.id}>{pageElement(page) ?? <PageStub id={page.id} />}</PageGate>}
            />
          ))}
        <Route path="*" element={<p role="alert">{t('shell.notFound')}</p>} />
      </Route>
    </Routes>
  );
}
