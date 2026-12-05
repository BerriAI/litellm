import { useId, useState } from 'react';
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { request } from '../../api/request';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';
import { ChatPane, usePlayground } from './playgroundState';

/** One server of `GET /admin/v1/me/mcp-servers`: the ones the caller may see. */
interface VisibleServer {
  server_id: string;
  name: string;
}

/** The MCP servers the caller may see, to attach to the conversation: the tools of the ones
 * checked are offered to the model, and the gateway's own authorization decides what they reach. */
export function McpAttach({ attached, onChange }: { attached: readonly string[]; onChange: (names: string[]) => void }) {
  const { t } = useTranslation();
  const groupId = useId();
  const { state } = useLoad(
    async (signal) =>
      (await request<{ items: VisibleServer[] }>('GET', '/admin/v1/me/mcp-servers', { signal })).data.items,
    'me-mcp-servers',
  );
  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  const servers = state.data;
  if (servers.length === 0) return <p>{t('pages.chat.mcp_none')}</p>;
  const toggle = (name: string, on: boolean) =>
    onChange(on ? [...attached, name] : attached.filter((existing) => existing !== name));
  return (
    <fieldset aria-labelledby={groupId}>
      <legend id={groupId}>{t('pages.chat.mcp_servers')}</legend>
      {servers.map((server) => (
        <label key={server.server_id}>
          <input
            type="checkbox"
            checked={attached.includes(server.name)}
            onChange={(event) => toggle(server.name, event.target.checked)}
          />{' '}
          <Text>{server.name}</Text>
        </label>
      ))}
    </fieldset>
  );
}

/** Chat with a model the caller may call, through the data plane, with a short-lived key held
 * in memory only. */
export function Chat() {
  const { t } = useTranslation();
  const { state } = usePlayground();
  const [attached, setAttached] = useState<string[]>([]);
  const section = (name: string, body: ReactNode) => (
    <section aria-labelledby={`chat-${name}`}>
      <h2 id={`chat-${name}`}>{t(`pages.chat.${name}`)}</h2>
      {body}
    </section>
  );
  let pane: ReactNode;
  if (state.status === 'loading') pane = <p role="status">{t('shell.loading')}</p>;
  else if (state.status === 'error') pane = <Failure error={state.error} />;
  else pane = <ChatPane pg={state.data} label={t('nav.chat')} mcpServers={attached} />;
  return (
    <>
      <h1>{t('nav.chat')}</h1>
      {section('model_select', <p>{t('pages.chat.model_select_hint')}</p>)}
      {section('multi_turn_stream', pane)}
      {section('mcp_attach', <McpAttach attached={attached} onChange={setAttached} />)}
      {section('attachments', <p>{t('pages.chat.attachments_hint')}</p>)}
      {section('playground_key_in_memory_only', <p>{t('pages.chat.key_note')}</p>)}
    </>
  );
}
