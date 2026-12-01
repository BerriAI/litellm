import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { Failure } from '../kit/Failure';
import { PanelView } from '../kit/Panels';
import { ChatPane, usePlayground } from './playgroundState';

/** Chat with a model the caller may call, through the data plane, with a short-lived key held
 * in memory only. */
export function Chat() {
  const { t } = useTranslation();
  const { state } = usePlayground();
  const section = (name: string, body: ReactNode) => (
    <section aria-labelledby={`chat-${name}`}>
      <h2 id={`chat-${name}`}>{t(`pages.chat.${name}`)}</h2>
      {body}
    </section>
  );
  let pane: ReactNode;
  if (state.status === 'loading') pane = <p role="status">{t('shell.loading')}</p>;
  else if (state.status === 'error') pane = <Failure error={state.error} />;
  else pane = <ChatPane pg={state.data} label={t('nav.chat')} />;
  return (
    <>
      <h1>{t('nav.chat')}</h1>
      {section('model_select', <p>{t('pages.chat.model_select_hint')}</p>)}
      {section('multi_turn_stream', pane)}
      {section('mcp_attach', <PanelView panel={{ kind: 'unavailable', routes: ['/admin/v1/me/mcp-servers'] }} />)}
      {section('attachments', <p>{t('pages.chat.attachments_hint')}</p>)}
      {section('playground_key_in_memory_only', <p>{t('pages.chat.key_note')}</p>)}
    </>
  );
}
