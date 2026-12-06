import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';

import { App } from './App';
import { AuthProvider } from './auth/AuthProvider';
import { initI18n } from './i18n';
import { applyBrand, getFullUiConfig } from './pages/custom/uiConfig';
import { LicenseProvider } from './shell/LicenseBanner';

async function start() {
  const config = await getFullUiConfig()
    .then((reply) => reply.data)
    .catch(() => undefined);
  if (config !== undefined) applyBrand(config.brand);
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
