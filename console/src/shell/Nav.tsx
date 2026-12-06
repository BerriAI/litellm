import { useTranslation } from 'react-i18next';
import { NavLink } from 'react-router-dom';

import { useMe } from '../auth/AuthProvider';
import type { UiConfigState } from '../pages/custom/uiConfig';
import { flaggedPages, listedInNav, visiblePages } from '../routes';

/** Navigation lists the pages whose permissions the caller holds and that the `nav_visibility`
 * list binding it (from `me`) names. */
export function Nav({ config }: { config: UiConfigState }) {
  const { t } = useTranslation();
  const { can, me } = useMe();
  const flags: Record<string, boolean> = typeof config === 'object' ? config.features : {};

  return (
    <nav aria-label={t('shell.navigation')}>
      <ul>
        {visiblePages(can)
          .filter((page) => {
            const flag = flaggedPages.get(page.id);
            return flag === undefined || flags[flag] === true;
          })
          .filter((page) => listedInNav(me?.navigation, page.id))
          .map((page) => (
            <li key={page.id}>
              <NavLink to={page.path}>{t(`nav.${page.id}`)}</NavLink>
            </li>
          ))}
      </ul>
    </nav>
  );
}
