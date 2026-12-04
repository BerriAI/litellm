import { useEffect, useId, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { request } from '../../api/request';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';

/** One plugin of `GET /api/plugins`: never its key. */
interface PublicPlugin {
  name: string;
  display_name: string;
  url: string;
}

/** What the frame of a plugin is allowed: scripts, forms and popups. The origin of a plugin is
 * never the console's (the gateway refuses to register one), so the sandbox holds. */
export const FRAME_SANDBOX = 'allow-scripts allow-same-origin allow-forms allow-popups';

/** The root of a plugin's frame: its URL with exactly one trailing slash. */
export function frameSource(url: string): string {
  return `${url.replace(/\/+$/, '')}/`;
}

/** The identity claim of the signed-in caller for one plugin, delivered only to the plugin's own
 * origin. It is fetched for this plugin alone, kept in memory and dropped when the plugin changes;
 * it is in no URL, storage or log. */
function PluginFrame({ plugin }: { plugin: PublicPlugin }) {
  const { t } = useTranslation();
  const frame = useRef<HTMLIFrameElement>(null);
  const claim = useRef<string | undefined>(undefined);
  const origin = new URL(plugin.url).origin;

  const deliver = () => {
    const target = frame.current?.contentWindow;
    if (target !== null && target !== undefined && claim.current !== undefined) {
      target.postMessage({ type: 'litellm-auth', session_claim: claim.current }, origin);
    }
  };

  useEffect(() => {
    let live = true;
    const path = `/api/plugins/auth-token?plugin_name=${encodeURIComponent(plugin.name)}`;
    void request<{ session_claim: string }>('GET', path).then(
      (reply) => {
        if (!live) return;
        claim.current = reply.data.session_claim;
        deliver();
      },
      () => undefined,
    );
    return () => {
      live = false;
      claim.current = undefined;
    };
  }, [plugin.name]);

  return (
    <iframe
      ref={frame}
      title={plugin.display_name}
      aria-label={t('widgets.ui_plugin_frame', { name: plugin.display_name })}
      src={frameSource(plugin.url)}
      sandbox={FRAME_SANDBOX}
      allow="clipboard-write"
      onLoad={deliver}
    />
  );
}

/** The enabled plugins, one frame at a time. */
export function UiPlugins() {
  const { t } = useTranslation();
  const pick = useId();
  const [chosen, setChosen] = useState<string | undefined>(undefined);
  const { state } = useLoad(
    async (signal) => (await request<PublicPlugin[]>('GET', '/api/plugins', { signal })).data,
    'ui-plugins',
  );
  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  if (state.data.length === 0) return <p>{t('widgets.ui_plugins_none')}</p>;
  const plugin = state.data.find((candidate) => candidate.name === chosen);
  return (
    <div>
      <label htmlFor={pick}>{t('fields.plugin')}</label>
      <select id={pick} value={chosen ?? ''} onChange={(event) => setChosen(event.target.value || undefined)}>
        <option value="">{t('widgets.ui_plugins_pick')}</option>
        {state.data.map((candidate) => (
          <option key={candidate.name} value={candidate.name}>
            {candidate.display_name}
          </option>
        ))}
      </select>
      {plugin === undefined ? null : (
        <>
          <p>
            <Text>{plugin.url}</Text>
          </p>
          <PluginFrame key={plugin.name} plugin={plugin} />
        </>
      )}
    </div>
  );
}
