import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate, useSearchParams } from 'react-router-dom';

import { request } from '../../api/request';
import { useAuth } from '../../auth/AuthProvider';
import { FormField } from '../../components/FormField';
import { Text } from '../../components/Text';
import { landingPath } from '../../routes';
import { Failure } from '../kit/Failure';
import { PanelView } from '../kit/Panels';
import type { Panel } from '../kit/types';
import { form } from '../specs/helpers';
import { getFullUiConfig } from './uiConfig';
import type { FullUiConfig } from './uiConfig';

interface OnboardingToken {
  token: string;
  login_url: string;
  expires_at: string;
}

/** A signed-in account takes the membership of an invitation addressed to it: the link is a secret,
 * typed into a masked field and sent once. */
const ACCEPT_INVITATION: Panel = form('accept_invitation', {
  method: 'POST',
  path: '/admin/v1/me/invitations/accept',
  fields: [{ name: 'invitation_link', type: 'password', required: true }],
});

/** An invited person trades the link for a password and a session, over the gateway's own
 * `/onboarding/*` routes (the only ones; the console has no second set). */
export function Onboarding() {
  const { t } = useTranslation();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const { refresh } = useAuth();
  const link = params.get('invite_link');
  const [token, setToken] = useState<OnboardingToken | undefined>(undefined);
  const [loadFailure, setLoadFailure] = useState<unknown>(undefined);
  const [config, setConfig] = useState<FullUiConfig | undefined>(undefined);
  const [password, setPassword] = useState('');
  const [failure, setFailure] = useState<unknown>(undefined);

  useEffect(() => {
    if (link === null) return;
    request<OnboardingToken>('GET', `/onboarding/get_token?invite_link=${encodeURIComponent(link)}`)
      .then((reply) => setToken(reply.data))
      .catch(setLoadFailure);
  }, [link]);

  useEffect(() => {
    getFullUiConfig()
      .then((reply) => setConfig(reply.data))
      .catch(() => undefined);
  }, []);

  async function claim(event: FormEvent) {
    event.preventDefault();
    if (token === undefined) return;
    setFailure(undefined);
    try {
      await request('POST', '/onboarding/claim_token', {
        body: { invitation_link: token.token, password },
      });
      const me = await refresh();
      navigate(landingPath((permission) => me.permissions?.includes(permission) ?? false, me.navigation), {
        replace: true,
      });
    } catch (error) {
      setFailure(error);
    }
  }

  const providers = config?.login.providers ?? [];
  return (
    <>
      <h1>{t('nav.onboarding')}</h1>
      <section aria-labelledby="onboarding-get_token_and_set_password">
        <h2 id="onboarding-get_token_and_set_password">
          {t('pages.onboarding.get_token_and_set_password')}
        </h2>
        {link === null ? <p role="alert">{t('pages.onboarding.no_link')}</p> : null}
        {loadFailure === undefined ? null : <Failure error={loadFailure} />}
        {link !== null && token === undefined && loadFailure === undefined ? (
          <p role="status">{t('shell.loading')}</p>
        ) : null}
        {token === undefined ? null : (
          <form onSubmit={(event) => void claim(event)} aria-label={t('actions.set_password')}>
            <FormField
              label={t('fields.new_password')}
              type="password"
              autoComplete="new-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
            />
            <button type="submit">{t('actions.set_password')}</button>
            {failure === undefined ? null : <Failure error={failure} />}
          </form>
        )}
      </section>
      <section aria-labelledby="onboarding-existing_account_accept">
        <h2 id="onboarding-existing_account_accept">{t('pages.onboarding.existing_account_accept')}</h2>
        <PanelView panel={ACCEPT_INVITATION} />
      </section>
      <section aria-labelledby="onboarding-sso_link_for_enforced_org">
        <h2 id="onboarding-sso_link_for_enforced_org">{t('pages.onboarding.sso_link_for_enforced_org')}</h2>
        {providers.length === 0 ? (
          <p>{t('pages.onboarding.no_sso')}</p>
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
    </>
  );
}

export function ssoPath(provider: { id: string; kind: string }): string {
  const kind = provider.kind === 'saml' ? 'saml' : 'oidc';
  return `/auth/v1/${kind}/${encodeURIComponent(provider.id)}/login`;
}
