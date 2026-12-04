import { describe, expect, it } from 'vitest';

import en from '../i18n/locales/en.json';
import { builtPageIds, specs } from './registry';
import { panelsOf } from './kit/types';
import { pages, publicPageIds } from '../routes';

const messages = en as Record<string, string>;

describe('page registry', () => {
  it('every registered page is built by the console', () => {
    const unbuilt = pages.map((page) => page.id).filter((id) => !builtPageIds.includes(id));
    expect(unbuilt).toEqual([]);
  });

  it('every page has a navigation label and unique path', () => {
    for (const page of pages) expect(messages[`nav.${page.id}`], page.id).toBeDefined();
    const paths = pages.map((page) => page.path);
    expect(new Set(paths).size).toBe(paths.length);
  });

  it('every function of a spec page has a heading and at least one panel', () => {
    for (const page of pages) {
      const spec = specs[page.id];
      if (spec === undefined) continue;
      expect(Object.keys(spec).sort(), page.id).toEqual([...page.functions].sort());
      for (const fn of page.functions) {
        expect(messages[`pages.${page.id}.${fn}`], `${page.id}.${fn}`).toBeDefined();
        const entry = spec[fn];
        expect(entry, `${page.id}.${fn}`).toBeDefined();
        if (entry !== undefined) expect(panelsOf(entry).length, `${page.id}.${fn}`).toBeGreaterThan(0);
      }
    }
  });

  it('a page that opens without a session requires no permission and names no license feature', () => {
    for (const page of pages.filter((p) => publicPageIds.has(p.id))) {
      expect(page.requires, page.id).toEqual([]);
      expect(page.gated, page.id).toEqual([]);
    }
  });

  it('a page that requires a permission is never public', () => {
    for (const page of pages.filter((p) => p.requires.length > 0)) expect(publicPageIds.has(page.id), page.id).toBe(false);
  });
});
