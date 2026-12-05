import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';

import { runtime } from '../../api/request';
import { safeReturnTo } from '../../auth/session';
import { Text } from '../../components/Text';
import { DEFAULT_RETURN, browser, takePending } from '../kit/oauthPending';
import type { Pending } from '../kit/oauthPending';

/** This page's own path: the address it leaves in the history once the code is read. */
const CALLBACK_PATH = '/mcp/oauth/callback';
/** The longest provider error text shown. */
const SHOWN_CHARS = 500;

/** What the provider's redirect carried. Held in memory for one check, never stored. */
interface Received {
  code: string | null;
  state: string | null;
  iss: string | null;
  error: string | null;
  description: string | null;
}

type Refusal = 'missing_state' | 'missing_code' | 'no_pending' | 'state_mismatch';

type Outcome =
  | { kind: 'checking' }
  | { kind: 'forwarded' }
  | { kind: 'refused'; reason: Refusal }
  | { kind: 'provider_error'; error: string; description: string | undefined };

function read(params: URLSearchParams): Received {
  return {
    code: params.get('code'),
    state: params.get('state'),
    iss: params.get('iss'),
    error: params.get('error'),
    description: params.get('error_description'),
  };
}

/** The decision on one redirect: a provider error is shown and nothing is forwarded; a code is
 * forwarded only with a state equal to the one this tab stored when it started the flow. */
function settle(received: Received, pending: Pending | undefined): { outcome: Outcome; forward?: string } {
  if (received.error !== null && received.error !== '') {
    const description = received.description === null ? undefined : received.description.slice(0, SHOWN_CHARS);
    return { outcome: { kind: 'provider_error', error: received.error.slice(0, SHOWN_CHARS), description } };
  }
  if (received.state === null || received.state === '') return { outcome: { kind: 'refused', reason: 'missing_state' } };
  if (received.code === null || received.code === '') return { outcome: { kind: 'refused', reason: 'missing_code' } };
  if (pending === undefined) return { outcome: { kind: 'refused', reason: 'no_pending' } };
  if (pending.state !== received.state) return { outcome: { kind: 'refused', reason: 'state_mismatch' } };
  // The gateway's own callback checks the state against the flow it parked, exchanges the code and
  // sends the browser back to the console path the flow was started with.
  const query = new URLSearchParams({ code: received.code, state: received.state });
  if (received.iss !== null && received.iss !== '') query.set('iss', received.iss);
  return { outcome: { kind: 'forwarded' }, forward: `${runtime.base}/callback?${query.toString()}` };
}

/** The landing page of an upstream MCP authorization (the reference's `/mcp/oauth/callback`). It
 * opens without a session, so a code never rides a sign-in redirect; it checks the `state` against
 * the one the console stored, drops the code from the address, and hands a checked code to the
 * gateway's `/callback`. A way back goes only to a path of this console. */
export function McpOAuthCallback() {
  const { t } = useTranslation();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const received = useRef<Received | undefined>(undefined);
  const started = useRef(false);
  const [outcome, setOutcome] = useState<Outcome>({ kind: 'checking' });
  const [back, setBack] = useState(DEFAULT_RETURN);
  if (!started.current && received.current === undefined) received.current = read(params);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const pending = takePending();
    const decided = settle(received.current ?? read(new URLSearchParams()), pending);
    received.current = undefined;
    setBack(safeReturnTo(pending?.return_to, window.location.origin) ?? DEFAULT_RETURN);
    setOutcome(decided.outcome);
    navigate(CALLBACK_PATH, { replace: true });
    if (decided.forward !== undefined) browser.go(decided.forward);
  }, [navigate]);

  const section = (fn: string, body: ReactNode) => (
    <section aria-labelledby={`mcp-${fn}`}>
      <h2 id={`mcp-${fn}`}>{t(`pages.mcp.${fn}`)}</h2>
      {body}
    </section>
  );
  let relay: ReactNode;
  if (outcome.kind === 'checking') relay = <p role="status">{t('shell.loading')}</p>;
  else if (outcome.kind === 'forwarded') relay = <p role="status">{t('pages.mcp.forwarded')}</p>;
  else if (outcome.kind === 'refused') relay = <p role="alert">{t(`pages.mcp.refused_${outcome.reason}`)}</p>;
  else relay = <p>{t('pages.mcp.nothing_forwarded')}</p>;
  return (
    <>
      <h1>{t('nav.mcp')}</h1>
      {section('state_checked_relay_to_gateway_callback', relay)}
      {section(
        'provider_error_shown',
        outcome.kind === 'provider_error' ? (
          <div role="alert">
            <p>{t('pages.mcp.provider_error')}</p>
            <p>
              <Text>{outcome.error}</Text>
            </p>
            {outcome.description === undefined ? null : (
              <p>
                <Text>{outcome.description}</Text>
              </p>
            )}
          </div>
        ) : (
          <p>{t('pages.mcp.no_provider_error')}</p>
        ),
      )}
      {section('same_origin_return_only', <Link to={back}>{t('pages.mcp.back')}</Link>)}
    </>
  );
}
