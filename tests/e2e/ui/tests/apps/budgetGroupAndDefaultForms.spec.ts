import { expect, test, type Locator, type Page } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";
import { masterKey, rootPath } from "../../helpers/traffic";

const appId = "e2e-app-forms";
const appGroupId = "e2e-app-forms-group";
const customer = "e2e-app-forms-customer";
const customerEndpoint = `/management/v1/customer_organizations/${customer}`;
const customerBudgetGroupsEndpoint = `${customerEndpoint}/default_budgets`;
const appEndpoint = `/management/v1/apps/${appId}`;
const appGroupEndpoint = `/management/v1/app_groups/${appGroupId}`;

type Method = "POST" | "PATCH" | "PUT" | "DELETE";

async function save(
  page: Page,
  control: Locator,
  method: Method,
  endpoint: string,
  expectedBody?: object,
) {
  const [response] = await Promise.all([
    page.waitForResponse(
      (res) =>
        res.request().method() === method &&
        new URL(res.url()).pathname === `${rootPath()}${endpoint}`,
    ),
    control.click(),
  ]);
  if (expectedBody !== undefined) {
    expect(response.request().postData()).toBe(JSON.stringify(expectedBody));
  }
  expect(
    response.ok(),
    `${method} ${endpoint} returned ${response.status()}: ${await response.text()}`,
  ).toBe(true);
  return response;
}

async function api(
  page: Page,
  method: Method | "GET",
  endpoint: string,
  body?: object,
) {
  const response = await page.request.fetch(`${rootPath()}${endpoint}`, {
    method,
    headers: { Authorization: `Bearer ${masterKey()}` },
    ...(body !== undefined ? { data: body } : {}),
  });
  expect(
    response.ok(),
    `${method} ${endpoint} returned ${response.status()}: ${await response.text()}`,
  ).toBe(true);
  return response;
}

const go = (page: Page, route: string) => page.goto(`${rootPath()}/ui${route}`);
const button = (scope: Page | Locator, name: string) =>
  scope.getByRole("button", { name, exact: true });

test.describe("Budget group and default forms", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH });
  test.describe.configure({ mode: "default" });

  const customerBudgetSites = [
    {
      name: "customer manage page",
      route: `/customers/manage?org=${customer}`,
    },
    {
      name: "customer usage page",
      route: `/customers/usage?org=${customer}&from=2026-01-01&to=2026-01-31`,
    },
  ] as const;

  for (const { name, route } of customerBudgetSites) {
    test(`updates customer organization budget from ${name}`, async ({
      page,
    }) => {
      const initial = await (await api(page, "GET", customerEndpoint)).json();
      await go(page, route);
      await page.getByRole("button", { name: /^(Edit|Add) budget$/ }).click();
      const dialog = page.getByRole("dialog");
      const limit = dialog.locator('input[type="number"]').first();
      await expect(limit).toBeVisible();
      try {
        await limit.fill("275");
        const response = await save(
          page,
          dialog.locator('button[type="submit"]'),
          "PATCH",
          customerEndpoint,
        );
        expect(JSON.parse(response.request().postData() ?? "{}")).toMatchObject(
          {
            budget: { max_budget: 275 },
          },
        );
        await expect(dialog).toBeHidden();
      } finally {
        await api(
          page,
          "PATCH",
          customerEndpoint,
          initial.budget
            ? {
                budget: {
                  max_budget: initial.budget.max_budget,
                  budget_duration: initial.budget.budget_duration ?? null,
                },
              }
            : { budget_id: null },
        );
      }
    });
  }

  test("saves and restores customer budget groups with revision guard", async ({
    page,
  }) => {
    const initial = await (await api(page, "GET", customerEndpoint)).json();
    await go(page, `/customers/manage?org=${customer}&tab=budget_groups`);
    await button(page, "Add budget group").click();
    const row = page.locator("main form").first();
    await row
      .getByRole("textbox", { name: /^Group name / })
      .last()
      .fill("E2E Tier");
    await row
      .getByRole("spinbutton", { name: "Max Budget (USD)" })
      .last()
      .fill("125");
    try {
      const response = await save(
        page,
        row.locator('button[type="submit"]'),
        "PATCH",
        customerBudgetGroupsEndpoint,
      );
      const sent = JSON.parse(response.request().postData() ?? "{}");
      expect(sent.expected_revision).toBe(initial.budget_groups_revision);
      expect(sent.default_budgets).toContainEqual(
        expect.objectContaining({ name: "E2E Tier", max_budget: 125 }),
      );
    } finally {
      const current = await (await api(page, "GET", customerEndpoint)).json();
      await api(page, "PATCH", customerBudgetGroupsEndpoint, {
        expected_revision: current.budget_groups_revision,
        default_budgets: (initial.default_budgets ?? []).map(
          (group: {
            budget_id: string;
            name: string;
            max_budget: number | null;
            budget_duration?: string | null;
          }) => ({
            budget_id: group.budget_id,
            name: group.name,
            max_budget: group.max_budget,
            ...(group.budget_duration
              ? { budget_duration: group.budget_duration }
              : {}),
          }),
        ),
        default_budget_template: initial.default_budget_template_id ?? null,
      });
    }
  });

  test("saves a custom member default budget for an app", async ({ page }) => {
    await go(page, `/apps/budget-groups?app_id=${appId}`);
    const appDefaultsForm = page.locator("main form").last();
    await appDefaultsForm.getByRole("combobox").first().click();
    await page.getByRole("option").last().click();
    const dialog = page.getByRole("dialog");
    await dialog.locator('input[type="number"]').first().fill("45");
    await dialog.locator('button[type="submit"]').click();
    await expect(dialog).toBeHidden();
    try {
      await save(
        page,
        appDefaultsForm.locator('button[type="submit"]'),
        "PATCH",
        appEndpoint,
        {
          default_customer_member_budget: {
            max_budget: 45,
            budget_duration: "1mo",
          },
        },
      );
    } finally {
      await api(page, "PATCH", appEndpoint, {
        default_customer_member_budget_id: null,
      });
    }
  });

  test("updates app group name and restores it", async ({ page }) => {
    await go(page, "/app-groups");
    await page
      .locator("main table tbody tr")
      .first()
      .getByRole("button")
      .last()
      .click();
    const dialog = page.getByRole("dialog");
    const nameInput = dialog
      .locator('input:not([type="checkbox"]):not([type="number"])')
      .first();
    await expect(nameInput).toHaveValue("E2E Forms App Group");
    try {
      await nameInput.fill("E2E Forms App Group Updated");
      const response = await save(
        page,
        dialog.locator('button[type="submit"]'),
        "PATCH",
        appGroupEndpoint,
      );
      expect(JSON.parse(response.request().postData() ?? "{}")).toMatchObject({
        name: "E2E Forms App Group Updated",
      });
      await expect(dialog).toBeHidden();
    } finally {
      await api(page, "PATCH", appGroupEndpoint, {
        name: "E2E Forms App Group",
      });
    }
  });
});
