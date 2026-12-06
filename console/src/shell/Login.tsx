import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate, useSearchParams } from 'react-router-dom';

import { dataPlaneRequest, runtime } from '../api/request';
import { ApiError } from '../api/errors';
import { useAuth } from '../auth/AuthProvider';
import type { Me } from '../api/client';
import { safeReturnTo } from '../auth/session';
import { FormField } from '../components/FormField';
import { Text } from '../components/Text';
import { getFullUiConfig } from '../pages/custom/uiConfig';
import type { FullUiConfig } from '../pages/custom/uiConfig';
import { ssoPath } from '../pages/custom/Onboarding';
import { Failure } from '../pages/kit/Failure';
import { landingPath } from '../routes';

/** The words for a refused sign-in: a wrong password and an unknown account read the same, so
 * the form never says which one it was. */
function failureKey(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 429) return 'login.throttled';
    if (error.status === 403) return 'login.forbidden';
    if (error.status >= 500) return 'login.unavailable';
  }
  return 'login.failed';
}

function Bootstrap() {
  const { t } = useTranslation();
  const [master, setMaster] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [failure, setFailure] = useState<unknown>(undefined);
  const [created, setCreated] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    try {
      await dataPlaneRequest('POST', `${runtime.base}/admin/v1/bootstrap`, master, {
        body: { email, password },
      });
      setMaster('');
      setPassword('');
      setCreated(true);
    } catch (error) {
      setFailure(error);
    }
  }

  if (created) return <p role="status">{t('login.bootstrapDone')}</p>;
  return (
    <form onSubmit={(event) => void submit(event)} aria-label={t('login.bootstrapTitle')}>
      <FormField
        label={t('fields.master_key')}
        type="password"
        autoComplete="off"
        value={master}
        onChange={(event) => setMaster(event.target.value)}
        required
      />
      <FormField
        label={t('login.email')}
        type="email"
        value={email}
        onChange={(event) => setEmail(event.target.value)}
        required
      />
      <FormField
        label={t('fields.new_password')}
        type="password"
        autoComplete="new-password"
        value={password}
        onChange={(event) => setPassword(event.target.value)}
        required
      />
      <button type="submit">{t('login.bootstrapSubmit')}</button>
      {failure === undefined ? null : <Failure error={failure} />}
    </form>
  );
}

export function Login() {
  const { t } = useTranslation();
  const { signIn } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [failed, setFailed] = useState<string | undefined>(undefined);
  const [config, setConfig] = useState<FullUiConfig | undefined>(undefined);

  useEffect(() => {
    getFullUiConfig()
      .then((reply) => setConfig(reply.data))
      .catch(() => undefined);
  }, []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    let me: Me;
    try {
      me = await signIn(email, password);
    } catch (error) {
      setFailed(failureKey(error));
      return;
    }
    const held = (permission: string) => me.permissions?.includes(permission) ?? false;
    navigate(safeReturnTo(params.get('return_to'), window.location.origin) ?? landingPath(held, me.navigation), {
      replace: true,
    });
  }

  const providers = config?.login.providers ?? [];
  return (
    <main id="main" tabIndex={-1}>
      {config?.brand.logo_url ? <img src={config.brand.logo_url} alt={t('shell.logo')} /> : null}
      <h1>{t('login.title')}</h1>
      <section aria-labelledby="login-local_login">
        <h2 id="login-local_login">{t('pages.login.local_login')}</h2>
        <form onSubmit={(event) => void submit(event)}>
          <FormField
            label={t('login.email')}
            type="email"
            autoComplete="username"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            required
          />
          <FormField
            label={t('login.password')}
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            error={failed === undefined ? undefined : t(failed)}
            required
          />
          <button type="submit">{t('login.submit')}</button>
        </form>
      </section>
      <section aria-labelledby="login-sso_redirect">
        <h2 id="login-sso_redirect">{t('pages.login.sso_redirect')}</h2>
        {providers.length === 0 ? (
          <p>{t('login.noProviders')}</p>
        ) : (
          <ul>
            {providers.map((provider) => (
              <li key={provider.id}>
                <a href={ssoPath(provider)}>
                  <Text>{provider.name}</Text>
                </a>
              </li>
            ))}
          </ul>
        )}
      </section>
      <section aria-labelledby="login-bootstrap_wizard">
        <h2 id="login-bootstrap_wizard">{t('pages.login.bootstrap_wizard')}</h2>
        {config?.bootstrap.initialized === false ? <Bootstrap /> : <p>{t('login.initialized')}</p>}
      </section>
      <section aria-labelledby="login-login_error_codes">
        <h2 id="login-login_error_codes">{t('pages.login.login_error_codes')}</h2>
        <ul>
          <li>{t('login.failed')}</li>
          <li>{t('login.forbidden')}</li>
          <li>{t('login.throttled')}</li>
          <li>{t('login.unavailable')}</li>
        </ul>
      </section>
    </main>
  );
}
