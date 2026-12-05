import { useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { firstTeam } from '../../aria/Aria';
import { request } from '../../api/request';
import { useMe } from '../../auth/AuthProvider';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';
import type { Playground as Session } from './playgroundState';

/** One server of `GET /admin/v1/me/mcp-servers`: the ones the caller may see. */
interface VisibleServer {
  server_id: string;
  name: string;
}

/** The agent `POST /admin/v1/agents` stored (only what the builder shows). */
interface StoredAgent {
  id: string;
  name: string;
}

const SHOWN_CHARS = 20_000;
/** The model prefix that addresses a stored agent on a chat request (design 8.23.7.1). */
const AGENT_PREFIX = 'a2a/';

/** The text of the first choice of a chat completion, or the raw reply when it has none. */
function answerOf(raw: string): string {
  try {
    const parsed = JSON.parse(raw) as { choices?: { message?: { content?: unknown } }[] };
    const content = parsed.choices?.[0]?.message?.content;
    if (typeof content === 'string') return content;
  } catch {
    // Not JSON: shown as it came.
  }
  return raw;
}

/** The playground agent builder (design 8.23.7.1): saves a stored agent definition of the caller
 * (its own, in its team) through `POST /admin/v1/agents` — a model group the caller may call, a
 * system prompt and MCP servers the caller may see — and chats with it as `a2a/<name>` with the
 * playground key. The gateway pins the group, judges the group and servers against the caller's
 * scope on every call and bills the caller's key; the builder decides none of that. */
export function AgentBuilder({ pg }: { pg: Session }) {
  const { t } = useTranslation();
  const { me } = useMe();
  const nameId = useId();
  const modelId = useId();
  const promptId = useId();
  const serversId = useId();
  const messageId = useId();
  const groups = pg.models.filter((model) => !model.startsWith(AGENT_PREFIX));
  const [name, setName] = useState('');
  const [group, setGroup] = useState(groups[0] ?? '');
  const [prompt, setPrompt] = useState('');
  const [chosen, setChosen] = useState<string[]>([]);
  const [saved, setSaved] = useState<StoredAgent | undefined>(undefined);
  const [message, setMessage] = useState('');
  const [reply, setReply] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const { state: servers } = useLoad(
    async (signal) =>
      (await request<{ items: VisibleServer[] }>('GET', '/admin/v1/me/mcp-servers', { signal })).data.items,
    'agent-builder-mcp-servers',
  );

  async function save(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setSaved(undefined);
    setReply(undefined);
    try {
      const stored = await request<StoredAgent>('POST', '/admin/v1/agents', {
        body: {
          name,
          card: { name, description: name },
          backend_kind: 'model_group',
          definition: {
            model_group: group,
            ...(prompt.trim() === '' ? {} : { system_prompt: prompt }),
            mcp_tools: chosen.map((server_id) => ({ server_id, auto_execute: true })),
            owner_team_id: me === undefined ? undefined : firstTeam(me.grants),
            owner_user_id: me?.user_id ?? undefined,
          },
        },
      });
      setSaved(stored.data);
    } catch (error) {
      setFailure(error);
    }
  }

  async function chat(event: FormEvent) {
    event.preventDefault();
    if (saved === undefined) return;
    setFailure(undefined);
    setReply(undefined);
    try {
      const resp = await pg.call('/v1/chat/completions', {
        model: `${AGENT_PREFIX}${saved.name}`,
        messages: [{ role: 'user', content: message }],
        stream: false,
      });
      setReply(answerOf(await resp.text()).slice(0, SHOWN_CHARS));
    } catch (error) {
      setFailure(error);
    }
  }

  const toggle = (id: string, on: boolean) =>
    setChosen((held) => (on ? [...held, id] : held.filter((existing) => existing !== id)));

  return (
    <div role="group" aria-label={t('pages.playground.agent_builder')}>
      <form onSubmit={(event) => void save(event)} aria-label={t('actions.save')}>
        <label htmlFor={nameId}>{t('fields.name')}</label>
        <input id={nameId} value={name} required onChange={(event) => setName(event.target.value)} />
        <label htmlFor={modelId}>{t('fields.model')}</label>
        <select id={modelId} value={group} onChange={(event) => setGroup(event.target.value)}>
          {groups.map((model) => (
            <option key={model} value={model}>
              {model}
            </option>
          ))}
        </select>
        <label htmlFor={promptId}>{t('fields.system_prompt')}</label>
        <textarea id={promptId} value={prompt} onChange={(event) => setPrompt(event.target.value)} />
        {servers.status === 'loading' ? <p role="status">{t('shell.loading')}</p> : null}
        {servers.status === 'error' ? <Failure error={servers.error} /> : null}
        {servers.status === 'ready' && servers.data.length > 0 ? (
          <fieldset aria-labelledby={serversId}>
            <legend id={serversId}>{t('pages.chat.mcp_servers')}</legend>
            {servers.data.map((server) => (
              <label key={server.server_id}>
                <input
                  type="checkbox"
                  checked={chosen.includes(server.server_id)}
                  onChange={(event) => toggle(server.server_id, event.target.checked)}
                />{' '}
                <Text>{server.name}</Text>
              </label>
            ))}
          </fieldset>
        ) : null}
        <button type="submit" disabled={name === '' || group === ''}>
          {t('actions.save')}
        </button>
      </form>
      {saved === undefined ? null : (
        <form onSubmit={(event) => void chat(event)} aria-label={t('actions.send')}>
          <p role="status">{t('pages.playground.agent_saved', { model: `${AGENT_PREFIX}${saved.name}` })}</p>
          <label htmlFor={messageId}>{t('fields.message')}</label>
          <input id={messageId} value={message} onChange={(event) => setMessage(event.target.value)} />
          <button type="submit" disabled={message === ''}>
            {t('actions.send')}
          </button>
        </form>
      )}
      {failure === undefined ? null : <Failure error={failure} />}
      {reply === undefined ? null : (
        <pre>
          <Text>{reply}</Text>
        </pre>
      )}
    </div>
  );
}
