import { useEffect, useId, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { PanelView } from '../kit/Panels';
import { form, body, id, list, num, text, unavailable } from '../specs/helpers';
import { McpAttach } from './Chat';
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

/** The SystemOne and decisions endpoints (design 8.23.3) and the stateless compliance checks
 * (8.23.22): data-plane routes any key may call, so the playground key reaches them. */
const MODES = ['/v1/decisions', '/v1/systemone', '/compliance/eu-ai-act', '/compliance/gdpr'] as const;

const SHOWN_CHARS = 20_000;
/** How many realtime events the log keeps, newest last. */
const KEPT_EVENTS = 50;

/** One request to a data-plane endpoint with a JSON body the reader writes; the reply is shown as
 * text, cut at a fixed length. */
function EndpointRunner({ pg, endpoints }: { pg: Session; endpoints: readonly string[] }) {
  const { t } = useTranslation();
  const selectId = useId();
  const bodyId = useId();
  const [path, setPath] = useState<string>(endpoints[0] ?? '');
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
        {endpoints.map((endpoint) => (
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

type SocketState = 'idle' | 'connecting' | 'open' | 'closed';

/** A realtime session over `/v1/realtime`: connect with a model, send JSON events, read the events
 * the gateway relays back (each cut at a fixed length). The socket closes with the page. */
function RealtimeRunner({ pg }: { pg: Session }) {
  const { t } = useTranslation();
  const modelId = useId();
  const eventId = useId();
  const [model, setModel] = useState(pg.models[0] ?? '');
  const [socketState, setSocketState] = useState<SocketState>('idle');
  const [events, setEvents] = useState<{ id: number; text: string }[]>([]);
  const [draft, setDraft] = useState('{"type": "session.update", "session": {}}');
  const [invalid, setInvalid] = useState(false);
  const [failure, setFailure] = useState<unknown>(undefined);
  const socket = useRef<WebSocket | undefined>(undefined);
  const next = useRef(0);

  useEffect(() => () => socket.current?.close(), []);

  async function connect() {
    setFailure(undefined);
    setEvents([]);
    socket.current?.close();
    setSocketState('connecting');
    try {
      const opened = await pg.realtime(model);
      socket.current = opened;
      opened.onopen = () => setSocketState('open');
      opened.onclose = () => setSocketState('closed');
      opened.onerror = () => setSocketState('closed');
      opened.onmessage = (message: MessageEvent) => {
        const shown = typeof message.data === 'string' ? message.data.slice(0, SHOWN_CHARS) : t('pages.playground.realtime_binary');
        setEvents((held) => [...held, { id: next.current++, text: shown }].slice(-KEPT_EVENTS));
      };
    } catch (error) {
      setSocketState('closed');
      setFailure(error);
    }
  }

  function send(event: FormEvent) {
    event.preventDefault();
    setInvalid(false);
    try {
      JSON.parse(draft);
    } catch {
      setInvalid(true);
      return;
    }
    socket.current?.send(draft);
  }

  return (
    <div role="group" aria-label={t('pages.playground.realtime')}>
      <label htmlFor={modelId}>{t('fields.model')}</label>
      <select id={modelId} value={model} onChange={(event) => setModel(event.target.value)}>
        {pg.models.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
      <button type="button" disabled={model === '' || socketState === 'connecting'} onClick={() => void connect()}>
        {t('actions.connect')}
      </button>
      <button type="button" disabled={socketState !== 'open'} onClick={() => socket.current?.close()}>
        {t('actions.disconnect')}
      </button>
      <p role="status">{t(`pages.playground.realtime_${socketState}`)}</p>
      <form onSubmit={send} aria-label={t('pages.playground.realtime_send')}>
        <label htmlFor={eventId}>{t('fields.body')}</label>
        <textarea id={eventId} value={draft} aria-invalid={invalid} onChange={(event) => setDraft(event.target.value)} />
        {invalid ? <p role="alert">{t('kit.invalidJson')}</p> : null}
        <button type="submit" disabled={socketState !== 'open'}>
          {t('actions.send')}
        </button>
      </form>
      {failure === undefined ? null : <Failure error={failure} />}
      <ol aria-label={t('pages.playground.realtime_events')}>
        {events.map((item) => (
          <li key={item.id}>
            <Text>{item.text}</Text>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Calls the data plane as the caller, with the short-lived key: chat (alone and side by side),
 * decisions, SystemOne and the compliance checks, every HTTP endpoint family, a realtime session,
 * the MCP servers the caller may see attached to both conversations, the vector stores and their
 * retrieval test, and the policy and guardrail tests. */
export function Playground() {
  const { t } = useTranslation();
  const { state } = usePlayground();
  const [attached, setAttached] = useState<string[]>([]);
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
              <ChatPane pg={pg} label={t('pages.playground.left')} mcpServers={attached} />
              <ChatPane pg={pg} label={t('pages.playground.right')} mcpServers={attached} />
              <EndpointRunner pg={pg} endpoints={MODES} />
            </>
          ))}
          {/* A saved agent of the reference builder is a model deployment `litellm_agent/<model>`
              carrying a system prompt and MCP tools; the gateway strips the prefix and stores no
              such definition, so there is no route to save or load one. */}
          <PanelView panel={unavailable('stored agent definition (litellm_agent/<model> with system prompt and MCP tools)')} />
        </>,
      )}
      {section(
        'endpoint_matrix_chat_responses_messages_images_audio_embeddings_realtime',
        <>
          {withSession((pg) => (
            <>
              <EndpointRunner pg={pg} endpoints={ENDPOINTS} />
              <RealtimeRunner pg={pg} />
            </>
          ))}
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
          <McpAttach attached={attached} onChange={setAttached} />
          <PanelView
            panel={list('/admin/v1/vector-stores', {
              columns: ['id', 'name', 'state', 'org_id', 'team_id', 'bytes', 'expires_at'],
            })}
          />
          <PanelView
            panel={form('search', {
              method: 'POST',
              path: '/admin/v1/vector-stores/{id}/search',
              needs: 'vector_stores:write',
              fields: [id, text('query', true), num('max_num_results')],
            })}
          />
        </>,
      )}
    </>
  );
}
