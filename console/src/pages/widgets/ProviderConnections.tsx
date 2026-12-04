import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { request } from '../../api/request';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';

const ROUTE = '/admin/v1/me/provider-connections';

interface Connection {
  credential_name: string;
  provider: string;
  connected: boolean;
  github_login: string | null;
  connected_at: string | null;
}

interface Challenge {
  user_code: string;
  verification_uri: string;
  expires_in: number;
  interval: number;
  flow_handle: string;
}

/** What `poll` answers: the device flow's state. Only `pending` and `slow_down` keep it going. */
type PollStatus = 'pending' | 'slow_down' | 'expired' | 'denied' | 'no_copilot_seat' | 'connected';

const MIN_INTERVAL_S = 1;

/** The link a person opens to type the code: only an `https` address is made a link. */
function httpsLink(uri: string): string | undefined {
  return uri.startsWith('https://') ? uri : undefined;
}

/** One device flow in progress. The sealed handle `poll` needs lives in this component's state and
 * ref only: it is never rendered, stored or put in a URL. */
function DeviceFlow({
  name,
  challenge,
  onEnd,
}: {
  name: string;
  challenge: Challenge;
  onEnd: (connected: boolean) => void;
}) {
  const { t } = useTranslation();
  const [status, setStatus] = useState<PollStatus>('pending');
  const [failure, setFailure] = useState<unknown>(undefined);
  const handle = useRef(challenge.flow_handle);
  const interval = useRef(Math.max(challenge.interval, MIN_INTERVAL_S));
  const ended = useRef(onEnd);
  ended.current = onEnd;

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const reply = await request<{ status: PollStatus }>(
          'POST',
          `${ROUTE}/${encodeURIComponent(name)}/poll`,
          { body: { flow_handle: handle.current }, idempotencyKey: crypto.randomUUID() },
        );
        if (stopped) return;
        setStatus(reply.data.status);
        if (reply.data.status === 'connected') {
          ended.current(true);
          return;
        }
        if (reply.data.status === 'pending' || reply.data.status === 'slow_down') {
          if (reply.data.status === 'slow_down') interval.current += MIN_INTERVAL_S;
          timer = setTimeout(() => void tick(), interval.current * 1000);
        }
      } catch (error) {
        if (!stopped) setFailure(error);
      }
    };
    timer = setTimeout(() => void tick(), interval.current * 1000);
    return () => {
      stopped = true;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [name]);

  const link = httpsLink(challenge.verification_uri);
  return (
    <div role="group" aria-label={t('widgets.device_flow')}>
      <p>{t('widgets.device_flow_instruction')}</p>
      {link === undefined ? (
        <p>
          <Text>{challenge.verification_uri}</Text>
        </p>
      ) : (
        <a href={link} target="_blank" rel="noreferrer noopener">
          <Text>{link}</Text>
        </a>
      )}
      <output>
        <code>
          <Text>{challenge.user_code}</Text>
        </code>
      </output>
      <p role="status" data-flow-status={status}>
        {t(`widgets.device_flow_${status}`)}
      </p>
      {failure === undefined ? null : <Failure error={failure} />}
      {status === 'pending' || status === 'slow_down' ? null : (
        <button type="button" onClick={() => onEnd(false)}>
          {t('actions.close')}
        </button>
      )}
    </div>
  );
}

/** The signed-in user's own provider connections: connect through the provider's device flow,
 * see who is connected, disconnect. A reply never carries a token. */
export function ProviderConnections() {
  const { t } = useTranslation();
  const { state, reload } = useLoad(
    async (signal) => (await request<{ items: Connection[] }>('GET', ROUTE, { signal })).data.items,
    ROUTE,
  );
  const [flow, setFlow] = useState<{ name: string; challenge: Challenge } | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);

  async function start(name: string) {
    setFailure(undefined);
    try {
      const reply = await request<Challenge>('POST', `${ROUTE}/${encodeURIComponent(name)}/start`, {
        idempotencyKey: crypto.randomUUID(),
      });
      setFlow({ name, challenge: reply.data });
    } catch (error) {
      setFailure(error);
    }
  }

  async function disconnect(name: string) {
    setFailure(undefined);
    try {
      await request<unknown>('DELETE', `${ROUTE}/${encodeURIComponent(name)}`);
      reload();
    } catch (error) {
      setFailure(error);
    }
  }

  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  return (
    <>
      <table>
        <caption>
          <Text>{ROUTE}</Text>
        </caption>
        <thead>
          <tr>
            <th scope="col">{t('widgets.column_credential')}</th>
            <th scope="col">{t('widgets.column_provider')}</th>
            <th scope="col">{t('widgets.column_connected')}</th>
            <th scope="col">{t('widgets.column_github_login')}</th>
            <th scope="col">{t('widgets.column_connected_at')}</th>
            <th scope="col">{t('kit.actions')}</th>
          </tr>
        </thead>
        <tbody>
          {state.data.length === 0 ? (
            <tr>
              <td colSpan={6}>{t('table.empty')}</td>
            </tr>
          ) : (
            state.data.map((row) => (
              <tr key={row.credential_name}>
                <td>
                  <Text>{row.credential_name}</Text>
                </td>
                <td>
                  <Text>{row.provider}</Text>
                </td>
                <td>{row.connected ? t('widgets.connected') : t('widgets.not_connected')}</td>
                <td>
                  <Text>{row.github_login ?? ''}</Text>
                </td>
                <td>
                  <Text>{row.connected_at ?? ''}</Text>
                </td>
                <td>
                  <button
                    type="button"
                    aria-label={`${t('actions.connect')} ${row.credential_name}`}
                    onClick={() => void start(row.credential_name)}
                  >
                    {t('actions.connect')}
                  </button>
                  {row.connected ? (
                    <button
                      type="button"
                      aria-label={`${t('actions.disconnect')} ${row.credential_name}`}
                      onClick={() => void disconnect(row.credential_name)}
                    >
                      {t('actions.disconnect')}
                    </button>
                  ) : null}
                </td>
              </tr>
            ))
          )}
        </tbody>
      </table>
      {failure === undefined ? null : <Failure error={failure} />}
      {flow === undefined ? null : (
        <DeviceFlow
          key={flow.name}
          name={flow.name}
          challenge={flow.challenge}
          onEnd={(connected) => {
            setFlow(undefined);
            if (connected) reload();
          }}
        />
      )}
    </>
  );
}
