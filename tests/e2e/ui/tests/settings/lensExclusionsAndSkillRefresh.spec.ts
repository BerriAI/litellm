import { randomUUID } from "node:crypto";
import { expect, test } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";
import { readBack } from "../../helpers/roundTrip";
import { masterKey } from "../../helpers/traffic";

const auth = { Authorization: `Bearer ${masterKey()}` };

test.use({ storageState: ADMIN_STORAGE_PATH });

test("An admin can stop Lens collection for a user and start it again", async ({
  page,
  request,
}) => {
  const userId = `e2e-lens-${randomUUID()}`;
  const excluded = async () =>
    (
      await readBack<{ user_ids: string[] }>(
        page,
        "/lens/admin/privacy/exclusions",
      )
    ).user_ids.includes(userId);
  const created = await request.post("/user/new", {
    data: { user_id: userId, auto_create_key: false },
    headers: auth,
  });
  expect(created.ok(), `/user/new returned ${created.status()}`).toBe(true);
  try {
    await page.goto("/ui/admin-panel/");
    await page.getByRole("tab", { name: "Lens Settings", exact: true }).click();
    await page.getByLabel("User ID", { exact: true }).fill(` ${userId} `);
    await page
      .getByRole("button", { name: "Add exclusion", exact: true })
      .click();
    await expect.poll(excluded).toBe(true);

    await page
      .getByRole("button", {
        name: `Remove exclusion for ${userId}`,
        exact: true,
      })
      .click();
    await expect.poll(excluded).toBe(false);
  } finally {
    await request.post("/user/delete", {
      data: { user_ids: [userId] },
      headers: auth,
    });
  }
});

test("The automatic skill refresh runs at the interval an admin picks until they turn it off", async ({
  page,
  request,
}) => {
  const schedule = () =>
    readBack<{ scheduled: boolean; interval_hours: number | null }>(
      page,
      "/skill-hub/refresh-schedule",
    );
  const reset = await request.delete("/skill-hub/refresh-schedule", {
    headers: auth,
  });
  expect(reset.ok(), `reset returned ${reset.status()}`).toBe(true);
  try {
    await page.goto("/ui/skills/");
    await expect(
      page.getByText("Automatic refresh is off", { exact: true }),
    ).toBeVisible();
    await page.getByLabel("Refresh every (hours)", { exact: true }).fill("12");
    await page.getByRole("button", { name: "Schedule", exact: true }).click();
    await expect
      .poll(schedule)
      .toMatchObject({ scheduled: true, interval_hours: 12 });

    await page.getByRole("button", { name: "Turn off", exact: true }).click();
    await expect.poll(schedule).toMatchObject({ scheduled: false });
  } finally {
    await request.delete("/skill-hub/refresh-schedule", { headers: auth });
  }
});
