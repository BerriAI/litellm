import { test, expect, APIRequestContext, Page as PlaywrightPage } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { Page } from "../../fixtures/pages";
import { navigateToPage, openKeyDetail } from "../../helpers/navigation";
import { captureRequestBody } from "../../helpers/roundTrip";
import { masterKey } from "../../helpers/traffic";

const master = masterKey();
const headers = { Authorization: `Bearer ${master}` };

async function twoServedModels(request: APIRequestContext): Promise<[string, string]> {
  const response = await request.get("/v1/models", { headers });
  expect(response.ok(), await response.text()).toBe(true);
  const ids = ((await response.json()).data as { id: string }[]).map((model) => model.id);
  expect(ids.length, `the proxy serves fewer than two models: ${ids.join(", ")}`).toBeGreaterThanOrEqual(2);
  return [ids[0], ids[1]];
}

async function storedKey(
  request: APIRequestContext,
  token: string,
): Promise<{ aliases: Record<string, unknown>; max_budget: number | null }> {
  const response = await request.get(`/key/info?key=${encodeURIComponent(token)}`, { headers });
  expect(response.ok(), await response.text()).toBe(true);
  return (await response.json()).info;
}

async function loginAsAdmin(page: PlaywrightPage): Promise<void> {
  await page.goto("/ui/login");
  await page.getByPlaceholder("Enter your username").fill("admin");
  await page.getByPlaceholder("Enter your password").fill(master);
  await page.getByRole("button", { name: "Login", exact: true }).click();
  await expect(page).toHaveURL((url) => url.pathname.startsWith("/ui") && !url.pathname.includes("login"));
}

async function saveKeySettings(page: PlaywrightPage): Promise<Record<string, unknown>> {
  return captureRequestBody(page, { method: "POST", urlIncludes: "/key/update" }, async () => {
    await page.getByRole("button", { name: "Save Changes" }).click();
  });
}

test("key settings show the stored model aliases, editing adds, removes, and clears them, and an unrelated save keeps them", async ({
  page,
  request,
}) => {
  const [firstModel, secondModel] = await twoServedModels(request);
  const keyAlias = `int_key_aliases_${randomUUID().replace(/-/g, "").slice(0, 12)}`;
  const created = await request.post("/key/generate", {
    headers,
    data: { key_alias: keyAlias, aliases: { "team-fast": firstModel } },
  });
  expect(created.ok(), await created.text()).toBe(true);
  const token = (await created.json()).token as string;
  try {
    await loginAsAdmin(page);
    await navigateToPage(page, Page.ApiKeys);
    await openKeyDetail(page, keyAlias);
    await page.getByRole("tab", { name: "Settings" }).click();
    const aliasSummary = page.getByTestId("key-model-aliases");
    await expect(aliasSummary, "Key Info does not show the alias stored at creation").toContainText(
      `team-fast -> ${firstModel}`,
    );

    await page.getByRole("button", { name: "Edit Settings" }).click();
    await page.getByLabel("Alias Name", { exact: true }).fill("team-cheap");
    await page.getByPlaceholder("Select target model").click();
    await page.getByRole("option", { name: secondModel, exact: true }).click();
    await page.getByRole("button", { name: "Add Alias" }).click();
    await page.getByRole("button", { name: "Delete team-fast" }).click();
    const edited = await saveKeySettings(page);
    expect(edited.aliases, "the edit form did not send the edited alias map").toEqual({ "team-cheap": secondModel });
    await expect
      .poll(async () => (await storedKey(request, token)).aliases)
      .toEqual({ "team-cheap": secondModel });
    await expect(aliasSummary).toContainText(`team-cheap -> ${secondModel}`);
    await expect(aliasSummary).not.toContainText("team-fast");

    await page.getByRole("button", { name: "Edit Settings" }).click();
    await page.getByRole("spinbutton", { name: "Max Budget (USD)" }).fill("7");
    const unrelated = await saveKeySettings(page);
    expect(unrelated, "a budget-only save must leave aliases off the update").not.toHaveProperty("aliases");
    await expect.poll(async () => (await storedKey(request, token)).max_budget).toBe(7);
    expect((await storedKey(request, token)).aliases, "a budget-only save changed the aliases").toEqual({
      "team-cheap": secondModel,
    });

    await page.getByRole("button", { name: "Edit Settings" }).click();
    await page.getByRole("button", { name: "Delete team-cheap" }).click();
    const cleared = await saveKeySettings(page);
    expect(cleared.aliases, "removing the last alias must send an empty map").toEqual({});
    await expect.poll(async () => (await storedKey(request, token)).aliases).toEqual({});
    await expect(aliasSummary).toContainText("No model aliases configured");
  } finally {
    const removed = await request.post("/key/delete", { headers, data: { keys: [token] } });
    expect(removed.ok() || removed.status() === 404, await removed.text()).toBe(true);
  }
});
