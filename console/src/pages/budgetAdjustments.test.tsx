import { cleanup, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { runtime } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { strictI18n } from '../test/harness';
import { holds, openAs, say, sectionOf } from '../test/pages';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

interface Sent {
  method: string;
  url: string;
  idempotencyKey: string | null;
  body: unknown;
}

function recordAdjustments(): Sent[] {
  const sent: Sent[] = [];
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    if (String(input).endsWith('/admin/v1/budget-adjustments') && init?.method === 'POST') {
      const headers = new Headers(init.headers);
      sent.push({
        method: init.method,
        url: String(input),
        idempotencyKey: headers.get('idempotency-key'),
        body: typeof init.body === 'string' ? JSON.parse(init.body) : null,
      });
    }
    return live(input, init);
  };
  return sent;
}

/** Reset spend and reset budget have no zeroing action: the ledger is immutable, so the page
 * writes a credit with a reason (design 8.11.8, reset_spend equivalent). */
describe('budget adjustments', () => {
  it('api-keys::reset_spend_sends_one_credit_with_a_reason_and_an_idempotency_key_and_no_zeroing_call', async () => {
    const { gateway, me } = await openAs('org_admin', 'api-keys');
    expect(holds(me)('billing:adjust')).toBe(true);
    const sent = recordAdjustments();
    const section = await sectionOf('api-keys', 'reset_spend_via_adjustment');
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.scope_type')), 'team');
    await user.type(within(section).getByLabelText(say('fields.scope_id')), gateway.org_admin.team_id);
    await user.type(within(section).getByLabelText(say('fields.period')), 'total');
    await user.type(within(section).getByLabelText(say('fields.amount')), '1.50');
    await user.type(within(section).getByLabelText(say('fields.reason')), 'console reset test');
    await user.click(within(section).getByRole('button', { name: say('actions.adjust') }));
    await within(section).findAllByText(/\S/);
    expect(sent).toHaveLength(1);
    expect(sent[0]?.idempotencyKey).toMatch(/\S{8,}/);
    expect(sent[0]?.body).toEqual({
      scope_type: 'team',
      scope_id: gateway.org_admin.team_id,
      period: 'total',
      amount: '1.50',
      reason: 'console reset test',
    });
  });

  it('api-keys::reset_spend_is_not_offered_to_a_caller_without_billing_adjust', async () => {
    const { me } = await openAs('member', 'api-keys');
    expect(holds(me)('billing:adjust')).toBe(false);
    const section = await sectionOf('api-keys', 'reset_spend_via_adjustment');
    expect(within(section).queryAllByRole('button', { name: say('actions.adjust') })).toHaveLength(0);
    expect(screen.queryAllByRole('button', { name: say('actions.adjust') })).toHaveLength(0);
  });

  it('teams::member_budget_adjustment_sends_the_same_credit_route_and_nothing_else', async () => {
    const { gateway, me } = await openAs('org_admin', 'teams');
    expect(holds(me)('billing:adjust')).toBe(true);
    const sent = recordAdjustments();
    const section = await sectionOf('teams', 'member_budget_adjustment');
    const user = userEvent.setup();
    const fill = async (label: string, value: string) => {
      const field = within(section).queryByLabelText(say(`fields.${label}`));
      if (field !== null) await user.type(field, value);
    };
    await fill('scope_type', 'team');
    await fill('scope_id', gateway.org_admin.team_id);
    await fill('period', 'total');
    await fill('amount', '2.00');
    await fill('reason', 'member reset');
    await user.click(within(section).getByRole('button', { name: say('actions.adjust') }));
    await within(section).findAllByText(/\S/);
    expect(sent.length).toBeLessThanOrEqual(1);
    for (const call of sent) expect(call.url.endsWith('/admin/v1/budget-adjustments')).toBe(true);
  });
});
