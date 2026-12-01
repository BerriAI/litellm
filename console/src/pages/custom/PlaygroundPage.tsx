import { useId, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { PanelView } from '../kit/Panels';
import { form, body, unavailable } from '../specs/helpers';
import { ChatPane, usePlayground } from './playgroundState';
import type { Playground as Session } from './playgroundState';

const ENDPOINTS = [
  '/v1/chat/completions',
  '/v1/responses',
  '/v1/messages',
  '/v1/embeddings',
  '/v1/images/generations',
  '/v1/audio/speech',
] as const;

const SHOWN_CHARS = 20_000;

/** One request to a data-plane endpoint with a JSON body the reader writes; the reply is shown as
 * text, cut at a fixed length. */
function EndpointRunner({ pg }: { pg: Session }) {
  const { t } = useTranslation();
  const selectId = useId();
  const bodyId = useId();
  const [path, setPath] = useState<string>(ENDPOINTS[0]);
  const [text, setText] = useState('{}');
  const [reply, setReply] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [invalid, setInvalid] = useState(false);

  async function run(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setReply(undefined);
    setInvalid(false);
    let parsed: unknown;
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      setInvalid(true);
      return;
    }
    try {
      const resp = await pg.call(path, parsed);
      const raw = await resp.text();
      setReply(raw.slice(0, SHOWN_CHARS));
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <form onSubmit={(event) => void run(event)} aria-label={t('actions.send')}>
      <label htmlFor={selectId}>{t('fields.endpoint')}</label>
      <select id={selectId} value={path} onChange={(event) => setPath(event.target.value)}>
        {ENDPOINTS.map((endpoint) => (
          <option key={endpoint} value={endpoint}>
            {endpoint}
          </option>
        ))}
      </select>
      <label htmlFor={bodyId}>{t('fields.body')}</label>
      <textarea id={bodyId} value={text} aria-invalid={invalid} onChange={(event) => setText(event.target.value)} />
      {invalid ? <p role="alert">{t('kit.invalidJson')}</p> : null}
      <button type="submit">{t('actions.send')}</button>
      {failure === undefined ? null : <Failure error={failure} />}
      {reply === undefined ? null : (
        <pre>
          <Text>{reply}</Text>
        </pre>
      )}
    </form>
  );
}

/** Calls the data plane as the caller, with the short-lived key: chat (alone and side by side),
 * every HTTP endpoint family, and the policy and guardrail tests. */
export function Playground() {
  const { t } = useTranslation();
  const { state } = usePlayground();
  const section = (name: string, content: ReactNode) => (
    <section aria-labelledby={`playground-${name}`}>
      <h2 id={`playground-${name}`}>{t(`pages.playground.${name}`)}</h2>
      {content}
    </section>
  );
  const withSession = (render: (pg: Session) => ReactNode): ReactNode => {
    if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
    if (state.status === 'error') return <Failure error={state.error} />;
    return render(state.data);
  };
  return (
    <>
      <h1>{t('nav.playground')}</h1>
      {section(
        'chat_compare_agent_builder_compliance_systemone',
        <>
          {withSession((pg) => (
            <>
              <ChatPane pg={pg} label={t('pages.playground.left')} />
              <ChatPane pg={pg} label={t('pages.playground.right')} />
            </>
          ))}
          <PanelView panel={unavailable('agent builder', 'compliance suite', 'systemone')} />
        </>,
      )}
      {section(
        'endpoint_matrix_chat_responses_messages_images_audio_embeddings_realtime',
        <>
          {withSession((pg) => (
            <EndpointRunner pg={pg} />
          ))}
          <PanelView panel={unavailable('/v1/realtime (a WebSocket, not a request)')} />
        </>,
      )}
      {section(
        'attach_mcp_vector_guardrail_policy',
        <>
          <PanelView
            panel={form('test', {
              method: 'POST',
              path: '/admin/v1/policies/test-pipeline',
              needs: 'policies:test',
              fields: [body],
            })}
          />
          <PanelView
            panel={form('test', {
              method: 'POST',
              path: '/admin/v1/guardrails/test',
              needs: 'guardrails:test',
              fields: [body],
            })}
          />
          <PanelView panel={unavailable('/admin/v1/me/mcp-servers', '/admin/v1/vector-stores')} />
        </>,
      )}
    </>
  );
}
