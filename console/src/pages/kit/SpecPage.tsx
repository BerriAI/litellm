import { useTranslation } from 'react-i18next';

import { RequirePermission } from '../../shell/RequirePermission';
import type { PageEntry } from '../../routes';
import { PanelView } from './Panels';
import { panelsOf } from './types';
import type { PageSpec } from './types';

/** A page made of its declared functions: a heading and the panels of each, in the order
 * `pages.json` lists them. The permission gate wraps the whole page; every panel shows its own
 * loading, empty and failure states. */
export function SpecPage({ entry, spec }: { entry: PageEntry; spec: PageSpec }) {
  const { t } = useTranslation();
  const content = (
    <>
      <h1>{t(`nav.${entry.id}`)}</h1>
      {entry.functions.map((name) => (
        <section key={name} aria-labelledby={`${entry.id}-${name}`}>
          <h2 id={`${entry.id}-${name}`}>{t(`pages.${entry.id}.${name}`)}</h2>
          {panelsOf(spec[name]).map((panel, at) => (
            <PanelView key={`${name}-${at}`} panel={panel} />
          ))}
        </section>
      ))}
    </>
  );
  return entry.requires.reduceRight(
    (inner, name) => <RequirePermission name={name}>{inner}</RequirePermission>,
    content,
  );
}
