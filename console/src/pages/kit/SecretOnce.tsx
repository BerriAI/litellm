import { useTranslation } from 'react-i18next';

import { Text } from '../../components/Text';

/** A secret the gateway returns once. It lives in the state of the component that asked for it,
 * is shown here until dismissed, and is written nowhere: not storage, not a URL. */
export function SecretOnce({ secret, onDismiss }: { secret: string; onDismiss: () => void }) {
  const { t } = useTranslation();
  return (
    <div role="status" aria-label={t('kit.secretTitle')}>
      <p>{t('kit.secretOnce')}</p>
      <output>
        <code>
          <Text>{secret}</Text>
        </code>
      </output>
      <button type="button" onClick={onDismiss}>
        {t('kit.secretDone')}
      </button>
    </div>
  );
}
