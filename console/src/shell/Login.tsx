import { useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate, useSearchParams } from 'react-router-dom';

import { useAuth } from '../auth/AuthProvider';
import type { Me } from '../api/client';
import { safeReturnTo } from '../auth/session';
import { FormField } from '../components/FormField';
import { landingPath } from '../routes';

export function Login() {
  const { t } = useTranslation();
  const { signIn } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [failed, setFailed] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    let me: Me;
    try {
      me = await signIn(email, password);
    } catch {
      setFailed(true);
      return;
    }
    const held = (permission: string) => me.permissions?.includes(permission) ?? false;
    navigate(safeReturnTo(params.get('return_to'), window.location.origin) ?? landingPath(held), {
      replace: true,
    });
  }

  return (
    <main id="main" tabIndex={-1}>
      <h1>{t('login.title')}</h1>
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
          error={failed ? t('login.failed') : undefined}
          required
        />
        <button type="submit">{t('login.submit')}</button>
      </form>
    </main>
  );
}
