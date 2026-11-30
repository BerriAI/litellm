import { render } from '@testing-library/react';
import type { ReactElement } from 'react';
import { MemoryRouter, useLocation } from 'react-router-dom';

import { App } from '../App';
import { login } from '../api/client';
import type { Credentials } from './gateway';
import { AuthProvider } from '../auth/AuthProvider';
import { initI18n } from '../i18n';
import { LicenseProvider } from '../shell/LicenseBanner';

export async function strictI18n(): Promise<void> {
  await initI18n('en', true);
}

export async function signIn(who: Credentials): Promise<void> {
  await login(who.email, who.password);
}

function Where() {
  const location = useLocation();
  return <span data-testid="location">{`${location.pathname}${location.search}`}</span>;
}

/** The whole console at `path`, with its providers and a probe that shows where the router is. */
export function renderApp(path: string, extra?: ReactElement) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <LicenseProvider>
        <AuthProvider>
          <App />
          <Where />
          {extra}
        </AuthProvider>
      </LicenseProvider>
    </MemoryRouter>,
  );
}
