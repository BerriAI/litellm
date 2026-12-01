import { cleanup } from '@testing-library/react';
import { afterEach, beforeEach, describe } from 'vitest';

import { clearBrowserCookies } from '../test/gateway';
import { strictI18n } from '../test/harness';
import { definePageCases } from '../test/pages';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

describe('admin-panel', () => definePageCases('admin-panel'));
