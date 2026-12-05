import { useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useHref } from 'react-router-dom';

import { request } from '../../api/request';
import { Failure } from '../kit/Failure';
import { DEFAULT_RETURN, browser, rememberPending, stateOf } from '../kit/oauthPending';

/** Starts the upstream authorization of a server draft: the gateway answers with the authorization
 * URL, whose `state` this tab keeps for the callback page to check, and the browser goes there. A
 * URL the console will not follow (not https, no state) and a browser that refuses to keep the state
 * start nothing. */
export function McpDraftOAuth() {
  const { t } = useTranslation();
  // The gateway sends the browser to this address after its callback: the console path with the
  // router's base, as the browser sees it.
  const returnHref = useHref(DEFAULT_RETURN);
  const draftId = useId();
  const clientId = useId();
  const scopesId = useId();
  const [draft, setDraft] = useState('');
  const [client, setClient] = useState('');
  const [scopes, setScopes] = useState('');
  const [failure, setFailure] = useState<unknown>(undefined);
  const [refused, setRefused] = useState<'unusable_url' | 'storage' | undefined>(undefined);

  async function start(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setRefused(undefined);
    const body = {
      return_to: returnHref,
      scopes: scopes
        .split(',')
        .map((scope) => scope.trim())
        .filter((scope) => scope !== ''),
      ...(client.trim() === '' ? {} : { client_id: client.trim() }),
    };
    try {
      const reply = await request<{ authorization_url: string }>(
        'POST',
        `/admin/v1/mcp-server-drafts/${encodeURIComponent(draft.trim())}/oauth/authorize`,
        { body },
      );
      const url = reply.data.authorization_url;
      const state = stateOf(url);
      if (state === undefined) {
        setRefused('unusable_url');
        return;
      }
      if (!rememberPending(state, DEFAULT_RETURN)) {
        setRefused('storage');
        return;
      }
      browser.go(url);
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <form onSubmit={(event) => void start(event)} aria-label={t('actions.authorize')}>
      <label htmlFor={draftId}>{t('fields.draft_id')}</label>
      <input id={draftId} type="text" required value={draft} onChange={(event) => setDraft(event.target.value)} />
      <label htmlFor={clientId}>{t('fields.client_id')}</label>
      <input id={clientId} type="text" value={client} onChange={(event) => setClient(event.target.value)} />
      <label htmlFor={scopesId}>{t('fields.scopes')}</label>
      <input id={scopesId} type="text" value={scopes} onChange={(event) => setScopes(event.target.value)} />
      <button type="submit">{t('actions.authorize')}</button>
      {refused === undefined ? null : <p role="alert">{t(`widgets.mcp_draft_oauth_${refused}`)}</p>}
      {failure === undefined ? null : <Failure error={failure} />}
    </form>
  );
}
