import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';

import { App } from './App';
import { getUiConfig } from './api/client';
import { AuthProvider } from './auth/AuthProvider';
import { initI18n } from './i18n';
import { LicenseProvider } from './shell/LicenseBanner';

async function start() {
  const config = await getUiConfig()
    .then((reply) => reply.data)
    .catch(() => undefined);
  await initI18n(config?.default_language ?? 'en');
  const root = document.getElementById('root');
  if (root === null) throw new Error('index.html has no #root');
  createRoot(root).render(
    <StrictMode>
      <BrowserRouter basename="/ui">
        <LicenseProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </LicenseProvider>
      </BrowserRouter>
    </StrictMode>,
  );
}

void start();
