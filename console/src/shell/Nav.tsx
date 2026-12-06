import { useTranslation } from 'react-i18next';
import { NavLink } from 'react-router-dom';

import { useMe } from '../auth/AuthProvider';
import { listedInNav, navigationOf } from '../pages/custom/uiConfig';
import type { UiConfigState } from '../pages/custom/uiConfig';
import { visiblePages } from '../routes';

/** Pages that exist only while the gateway's console feature flag of that name is on (OD-14). */
const FLAGGED: ReadonlyMap<string, string> = new Map([
  ['telemetry', 'telemetry'],
  ['moyai', 'moyai'],
]);

/** Navigation lists the pages whose permissions the caller holds and that the gateway's
 * `nav_visibility` setting lists for it. */
export function Nav({ config }: { config: UiConfigState }) {
  const { t } = useTranslation();
  const { can } = useMe();
  const flags: Record<string, boolean> = typeof config === 'object' ? config.features : {};
  const navigation = navigationOf(config);

  return (
    <nav aria-label={t('shell.navigation')}>
      <ul>
        {visiblePages(can)
          .filter((page) => {
            const flag = FLAGGED.get(page.id);
            return flag === undefined || flags[flag] === true;
          })
          .filter((page) => listedInNav(navigation, can, page.id))
          .map((page) => (
            <li key={page.id}>
              <NavLink to={page.path}>{t(`nav.${page.id}`)}</NavLink>
            </li>
          ))}
      </ul>
    </nav>
  );
}
