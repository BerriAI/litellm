import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { runtime } from '../api/request';
import { Text } from '../components/Text';

interface Notice {
  feature: string | undefined;
  dismiss: () => void;
}

const LicenseNotice = createContext<Notice>({ feature: undefined, dismiss: () => undefined });

/** Remembers the licensed feature the last refused call named (403 `license_required`). */
export function LicenseProvider({ children }: { children: ReactNode }) {
  const [feature, setFeature] = useState<string | undefined>(undefined);
  const dismiss = useCallback(() => setFeature(undefined), []);
  useEffect(() => {
    runtime.onLicenseRequired = setFeature;
    return () => {
      runtime.onLicenseRequired = undefined;
    };
  }, []);
  const value = useMemo(() => ({ feature, dismiss }), [feature, dismiss]);
  return <LicenseNotice.Provider value={value}>{children}</LicenseNotice.Provider>;
}

export function useLicenseNotice(): Notice {
  return useContext(LicenseNotice);
}

/** Says which feature the license lacks. Pages under it offer only what narrows a setting:
 * disabling, deleting, tightening; the server refuses anything wider. */
export function LicenseBanner() {
  const { t } = useTranslation();
  const { feature, dismiss } = useLicenseNotice();
  if (feature === undefined) return null;
  return (
    <div role="status">
      <p>
        <Text>{t('license.banner', { feature })}</Text>
      </p>
      <button type="button" onClick={dismiss}>
        {t('license.dismiss')}
      </button>
    </div>
  );
}
