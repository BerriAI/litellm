import { useTranslation } from 'react-i18next';

import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { usePlayground } from './playgroundState';

/** The model ids the caller may call, as the data plane lists them. The page shows no price or
 * context window: `GET /v1/models` does not return one. */
export function ModelList() {
  const { t } = useTranslation();
  const { state } = usePlayground();
  return (
    <>
      <h1>{t('nav.chat-models')}</h1>
      <section aria-labelledby="chat-models-models_with_price_and_context">
        <h2 id="chat-models-models_with_price_and_context">
          {t('pages.chat-models.models_with_price_and_context')}
        </h2>
        {state.status === 'loading' ? <p role="status">{t('shell.loading')}</p> : null}
        {state.status === 'error' ? <Failure error={state.error} /> : null}
        {state.status === 'ready' ? (
          state.data.models.length === 0 ? (
            <p>{t('table.empty')}</p>
          ) : (
            <ul>
              {state.data.models.map((id) => (
                <li key={id}>
                  <Text>{id}</Text>
                </li>
              ))}
            </ul>
          )
        ) : null}
        <p>{t('pages.chat-models.price_missing')}</p>
      </section>
    </>
  );
}
