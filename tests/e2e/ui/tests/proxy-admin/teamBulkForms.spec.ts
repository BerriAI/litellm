import { test, expect, type Page as PlaywrightPage } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";
import { Page } from "../../fixtures/pages";
import { navigateToPage, dismissFeedbackPopup, clickTeamId } from "../../helpers/navigation";
import { readBack } from "../../helpers/roundTrip";
import { CHAT_MODEL_A, masterKey } from "../../helpers/traffic";

interface TeamInfoResponse {
  team_info: {
    members_with_roles: { user_id?: string; user_email?: string; role?: string }[];
  };
  team_memberships: {
    user_id: string;
    litellm_budget_table: { max_budget: number | null } | null;
  }[];
  keys?: { token?: string; max_budget?: number | null; key_alias?: string | null }[];
}

const auth = () => ({ Authorization: `Bearer ${masterKey()}` });

async function teamInfo(page: PlaywrightPage, teamId: string): Promise<TeamInfoResponse> {
  return readBack<TeamInfoResponse>(page, `/team/info?team_id=${encodeURIComponent(teamId)}`);
}

test.describe("Proxy Admin - Team bulk forms", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH });

  const createdTeams: string[] = [];
  const createdUsers = new Set<string>();

  test.afterEach(async ({ request }) => {
    for (const teamId of createdTeams.splice(0)) {
      await request.post("/team/delete", { headers: auth(), data: { team_ids: [teamId] } });
    }
    if (createdUsers.size > 0) {
      await request.post("/user/delete", { headers: auth(), data: { user_ids: [...createdUsers] } });
      createdUsers.clear();
    }
  });

  test("Bulk adding members, generating member keys, and bulk editing key budget persists", async ({
    page,
    request,
  }) => {
    const stamp = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
    const teamAlias = `e2e-team-bulk-${stamp}`;
    const emailA = `e2e-bulk-a-${stamp}@example.com`;
    const emailB = `e2e-bulk-b-${stamp}@example.com`;

    const teamRes = await request.post("/team/new", {
      headers: auth(),
      data: {
        team_alias: teamAlias,
        models: [CHAT_MODEL_A],
      },
    });
    expect(teamRes.ok(), `POST /team/new failed (${teamRes.status()}): ${await teamRes.text()}`).toBe(true);
    const teamId = (await teamRes.json()).team_id as string;
    createdTeams.push(teamId);

    await navigateToPage(page, Page.Teams);
    await dismissFeedbackPopup(page);
    await clickTeamId(page, teamId);

    await page.getByRole("tab", { name: "Members" }).click();
    await page.getByRole("button", { name: "Bulk add members" }).click();

    const addDialog = page.getByRole("dialog");
    await expect(addDialog).toBeVisible({ timeout: 10_000 });
    await addDialog.locator("textarea").fill(`${emailA}\n${emailB}`);
    await addDialog.locator('input[inputmode="decimal"]').fill("40");
    await addDialog.locator('[data-slot="dialog-footer"] button').last().click();

    await expect
      .poll(
        async () => {
          const info = await teamInfo(page, teamId);
          const added = info.team_info.members_with_roles.filter(
            (m) => m.user_email === emailA || m.user_email === emailB,
          );
          for (const member of added) {
            if (member.user_id) createdUsers.add(member.user_id);
          }
          const budgets = added.map((member) => {
            const membership = info.team_memberships.find((m) => m.user_id === member.user_id);
            return membership?.litellm_budget_table?.max_budget ?? null;
          });
          return budgets.filter((b) => b === 40).length;
        },
        { message: "bulk-added members with budget 40 never appeared in /team/info", timeout: 20_000 },
      )
      .toBe(2);

    await page.keyboard.press("Escape");
    await expect(addDialog).toBeHidden({ timeout: 10_000 });

    await page.getByRole("button", { name: "Create keys for members" }).click();
    const keysDialog = page.getByRole("dialog");
    await expect(keysDialog).toBeVisible({ timeout: 10_000 });
    await keysDialog.locator("input").first().fill(`e2e-${stamp}-{user_id}`);
    await keysDialog.locator('input[inputmode="decimal"]').fill("25");
    await keysDialog.locator('[data-slot="dialog-footer"] button').last().click();

    await expect
      .poll(
        async () => {
          const info = await teamInfo(page, teamId);
          return (info.keys ?? []).filter((k) => k.max_budget === 25).length;
        },
        { message: "bulk-generated keys never appeared in /team/info", timeout: 20_000 },
      )
      .toBeGreaterThanOrEqual(2);

    await page.keyboard.press("Escape");
    await expect(keysDialog).toBeHidden({ timeout: 10_000 });

    await page.getByRole("tab", { name: "Virtual Keys" }).click();
    await page.getByRole("button", { name: "Select keys" }).click();
    const firstCheckbox = page
      .locator('main table tbody input[type="checkbox"], main table tbody [role="checkbox"]')
      .first();
    await expect(firstCheckbox).toBeVisible({ timeout: 10_000 });
    await firstCheckbox.click();
    await page.getByRole("button", { name: "Actions" }).click();
    await page.getByRole("menuitem", { name: "Set budget" }).click();

    const editDialog = page.getByRole("dialog");
    await expect(editDialog).toBeVisible({ timeout: 10_000 });
    await editDialog.locator("input").first().fill("120");
    await editDialog.locator('[data-slot="dialog-footer"] button').last().click();

    await expect
      .poll(
        async () => {
          const info = await teamInfo(page, teamId);
          return (info.keys ?? []).some((k) => k.max_budget === 120);
        },
        { message: "bulk-edited key budget never persisted in /team/info", timeout: 20_000 },
      )
      .toBe(true);
  });
});
