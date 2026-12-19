import { expect, test, type APIRequestContext, type Browser, type Page, type TestInfo } from "@playwright/test";
import { ADMIN_STORAGE_PATH, E2E_INTERNAL_USER_EMAIL, INTERNAL_USER_STORAGE_PATH } from "../constants";
import { masterKey, rootPath, uniqueSuffix } from "../helpers/traffic";

test.use({ storageState: ADMIN_STORAGE_PATH });

const agents = `${rootPath()}/v1/agents`;
const proposals = `${rootPath()}/v1/change_requests`;
const screen = `${rootPath()}/ui/agents`;
const button = (page: Page, name: string) => page.getByRole("button", { name, exact: true });

async function assertFits(page: Page) {
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await expect.poll(() => dialog.evaluate((el) => ({
    overflow: el.scrollWidth - el.clientWidth,
    outside: Math.max(0, el.clientWidth - innerWidth),
  }))).toEqual({ overflow: 0, outside: 0 });
}

// Both tests depend on one proxy-wide setting, so they cannot overlap.
test.describe.configure({ mode: "serial" });

const headers = { Authorization: `Bearer ${masterKey()}` };

async function setReviews(request: APIRequestContext, enabled: boolean) {
  const field = { field_name: "enable_change_requests", config_type: "general_settings" };
  const saved = enabled
    ? await request.post(`${rootPath()}/config/field/update`, { headers, data: { ...field, field_value: true } })
    : await request.post(`${rootPath()}/config/field/delete`, { headers, data: field });
  expect(saved.ok()).toBe(true);
  // Each proxy process picks the setting up on its own, so wait until answers stop differing.
  let agreed = 0;
  await expect.poll(async () => {
    const settings = await (await request.get(`${rootPath()}/get/ui_settings`, { headers })).json();
    agreed = (settings.enable_change_requests === true) === enabled ? agreed + 1 : 0;
    return agreed;
  }, { intervals: [2000], timeout: 60000 }).toBeGreaterThanOrEqual(5);
}

function recordChangeCalls(page: Page) {
  const calls: string[] = [];
  page.on("request", (call) => {
    const path = new URL(call.url()).pathname;
    if (path.startsWith(proposals) || path.endsWith("/rollback")) calls.push(path);
  });
  return calls;
}

test("Agents shows no review workflow by default", async ({ page }, testInfo) => {
  const changes = recordChangeCalls(page);
  for (const [view, width, height] of [["queue", 1280, 720], ["propose", 390, 844]] as const) {
    await page.setViewportSize({ width, height });
    await page.goto(`${screen}?changes=${view}`);
    await expect(button(page, "Add New Agent")).toBeVisible();
    await page.waitForLoadState("networkidle");
    for (const name of ["Propose a change", "My proposals", "Change requests", "Version history"]) {
      await expect(button(page, name)).toHaveCount(0);
    }
    expect(changes).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath(`off-${view}.png`) });
  }
});

test("Agents enforces independent review when change requests are enabled", async ({
  page,
  request,
  browser,
}, testInfo) => {
  test.slow();
  await setReviews(request, true);
  try {
    await reviewAnAgent(page, request, browser, testInfo);
  } finally {
    await setReviews(request, false);
  }
});

async function reviewAnAgent(page: Page, request: APIRequestContext, browser: Browser, testInfo: TestInfo) {
  const changes = recordChangeCalls(page);
  await page.goto(`${screen}?changes=queue`);
  await expect(page.getByRole("dialog", { name: "Change requests" })).toBeVisible();
  await expect.poll(() => changes.length).toBeGreaterThan(0);
  const users = await request.get(`${rootPath()}/user/list`, { headers, params: { user_email: E2E_INTERNAL_USER_EMAIL } });
  expect(users.ok()).toBe(true);
  const [{ user_id }] = (await users.json()).users.filter((user: { user_email: string }) =>
    user.user_email === E2E_INTERNAL_USER_EMAIL,
  );
  const name = `review_${uniqueSuffix().replaceAll("-", "_")}`;
  const team = await request.post(`${rootPath()}/team/new`, {
    headers,
    data: { team_alias: name, members_with_roles: [{ user_id, role: "user" }] },
  });
  expect(team.ok()).toBe(true);
  const { team_id } = await team.json();
  const member = await browser.newPage({
    baseURL: new URL(page.url()).origin,
    storageState: INTERNAL_USER_STORAGE_PATH,
    viewport: { width: 390, height: 844 },
  });
  let id: string | undefined;
  try {
    const warm = member.waitForResponse((reply) => new URL(reply.url()).pathname === agents);
    await member.goto(screen);
    expect((await warm).ok()).toBe(true);
    const created = await request.post(agents, {
      headers,
      data: {
        agent_name: name,
        agent_card_params: {
          name,
          description: "before review",
          version: "1.0",
          protocolVersion: "0.3",
          capabilities: {},
          defaultInputModes: ["text"],
          defaultOutputModes: ["text"],
          skills: [],
        },
        litellm_params: { cost_per_query: 0.5 },
      },
    });
    expect(created.ok()).toBe(true);
    id = (await created.json()).agent_id;
    if (!id) throw new Error("Created agent is missing its ID");
    const grant = await request.post(`${rootPath()}/team/update`, {
      headers,
      data: { team_id, object_permission: { agents: [id] } },
    });
    expect(grant.ok()).toBe(true);
    expect((await grant.json()).data.object_permission.agents).toEqual([id]);
    async function loadMemberVersion(version: number, url = screen) {
      await expect.poll(async () => {
        const list = member.waitForResponse((reply) => new URL(reply.url()).pathname === agents);
        await member.goto(url);
        const reply = await list;
        if (!reply.ok()) return { status: reply.status() };
        const data: { agent_id: string; version: number }[] = await reply.json();
        return { count: data.length, version: data.find((agent) => agent.agent_id === id)?.version };
      }, { timeout: 30000 }).toMatchObject({ version });
    }
    await loadMemberVersion(1);
    await button(member, "Propose a change").click();
    const form = member.getByRole("dialog");
    await form.getByRole("combobox", { name: "Team" }).selectOption(team_id);
    await form.getByRole("combobox", { name: "Agent" }).selectOption(id);
    const description = form.getByRole("textbox", { name: "Description", exact: true });
    await expect(description).toHaveValue("before review");
    await description.fill("ready for review");
    await form.getByLabel("Cost per query").fill("0");
    const items = "[1,0,false,null]";
    const advanced = form.getByText("Skills, options, and headers", { exact: true });
    const enterOptions = async () =>
      form.getByLabel(/Additional LiteLLM options/).fill(`{"extra_body":{"items":${items}}}`);
    await advanced.click();
    await enterOptions();
    await assertFits(member);
    await member.screenshot({ path: testInfo.outputPath("member.png") });
    const submit = async (version = 1) => {
      const response = member.waitForResponse((reply) =>
        reply.request().method() === "POST" && reply.url().endsWith(proposals),
      );
      await button(member, "Submit for review").click();
      const posted = await response;
      expect(posted.status()).toBe(201);
      expect(posted.request().postDataJSON()).toEqual({
        resource_type: "agent", team_id, resource_id: id, made_from: version,
        change: {
          agent_card_params: { description: "ready for review" },
          litellm_params: { cost_per_query: 0, extra_body: { items: JSON.parse(items) } },
        },
      });
      expect(posted.request().postData()).toContain(`"items":${items}`);
      await expect(button(member, "Withdraw proposal")).toBeVisible();
      await expect(button(member, "Deploy")).toHaveCount(0);
      return (await posted.json()).id;
    };
    const first = await submit();
    await button(page, "Refresh").click();
    await page.getByRole("button").filter({ hasText: id }).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText("before review");
    await expect(dialog).toContainText("ready for review");
    await expect(dialog).toContainText("litellm_params.cost_per_query");
    // extra_body can hold a credential, so a reviewer learns that it changed and not what it says.
    await expect(dialog).toContainText("litellm_params.extra_body.items");
    await expect(dialog).not.toContainText(items);
    await expect(button(page, "Reject")).toBeDisabled();
    await dialog.getByLabel(/Reviewer note/).fill("Check one more time");
    await assertFits(page);
    await page.screenshot({ path: testInfo.outputPath("review.png") });
    await button(page, "Reject").click();
    await expect(dialog.getByRole("heading", { name: /Rejected/ })).toBeVisible();
    await member.goto(`${screen}?changes=queue&changeId=${first}`);
    await expect(form).toContainText("Check one more time");
    await button(member, "Revise and propose again").click();
    await expect(description).toHaveValue("ready for review");
    await enterOptions();
    await submit();
    await button(member, "Withdraw proposal").click();
    await expect(form.getByRole("heading", { name: /Withdrawn/ })).toBeVisible();
    await member.goto(`${screen}?changes=queue&changeId=${first}`);
    await button(member, "Revise and propose again").click();
    await enterOptions();
    const finalId = await submit();
    await page.goto(`${screen}?changes=queue&changeId=${finalId}`);
    await button(page, "Deploy").click();
    await expect(dialog.getByRole("heading", { name: /Deployed/ })).toBeVisible();
    await expect(dialog).toContainText("Version 2");
    const readAgent = async () => (await request.get(`${agents}/${id}`, { headers })).json();
    await expect.poll(readAgent, { timeout: 30000 }).toMatchObject({
      version: 2, agent_card_params: { description: "ready for review" }, litellm_params: { cost_per_query: 0 },
    });
    await page.goto(screen);
    await button(page, "Version history").click();
    await dialog.getByLabel("Agent ID").fill(id);
    await button(page, "View versions").click();
    await dialog.getByRole("button", { name: /Version 1/ }).click();
    await button(page, "Restore version").click();
    await button(page, "Confirm restore").click();
    await expect(dialog).toContainText("Restored from v1");
    await expect.poll(readAgent, { timeout: 30000 }).toMatchObject({
      version: 3, agent_card_params: { description: "before review" }, litellm_params: { cost_per_query: 0.5 },
    });
    await page.screenshot({ path: testInfo.outputPath("restored.png") });
    await page.keyboard.press("Escape");
    await expect(button(page, "Version history")).toBeFocused();
    await loadMemberVersion(3);
    await button(member, "Propose a change").click();
    await form.getByRole("combobox", { name: "Team" }).selectOption(team_id);
    await form.getByRole("combobox", { name: "Agent" }).selectOption(id);
    await description.fill("ready for review");
    await form.getByLabel("Cost per query").fill("0");
    await advanced.click();
    await enterOptions();
    const losingId = await submit(3);
    const pending = `${screen}?changes=queue&changeId=${losingId}`;
    await page.goto(pending);
    await expect(button(page, "Deploy")).toBeEnabled();
    const saved = await request.patch(`${agents}/${id}`, { headers, data: { rpm_limit: 71 } });
    expect(saved.ok()).toBe(true);
    expect((await saved.json()).version).toBe(4);
    const decided = page.waitForResponse((r) => r.url().endsWith(`${proposals}/${losingId}/decide`));
    await button(page, "Deploy").click();
    const refused = await decided;
    expect(refused.status()).toBe(409);
    expect((await refused.json()).detail).toMatchObject({ code: "stale_version", current_version: 4 });
    await expect(dialog).toContainText("Current version: v4");
    await expect(button(page, "Deploy")).toBeDisabled();
    await dialog.getByRole("button", { name: "Refresh", exact: true }).first().click();
    await expect(dialog).toContainText("This proposal cannot deploy");
    await expect(button(page, "Deploy")).toBeDisabled();
    await page.screenshot({ path: testInfo.outputPath("conflict.png") });
    await loadMemberVersion(4, pending);
    await expect(button(member, "Withdraw proposal")).toBeEnabled();
    await button(member, "Revise and propose again").click();
    await expect(description).toHaveValue("ready for review");
    await expect(button(member, "Submit for review")).toBeDisabled();
    await form.getByRole("checkbox", { name: /I reviewed v4/ }).check();
    await enterOptions();
    const revised = await submit(4);
    expect(revised).not.toEqual(losingId);
    await page.goto(`${screen}?changes=queue&changeId=${revised}`);
    await button(page, "Deploy").click();
    await expect(dialog.getByRole("heading", { name: /Deployed/ })).toBeVisible();
    await expect.poll(readAgent, { timeout: 30000 }).toMatchObject({
      version: 5, rpm_limit: 71, agent_card_params: { description: "ready for review" },
    });
    await member.goto(pending);
    await button(member, "Withdraw proposal").click();
    await expect(form.getByRole("heading", { name: /Withdrawn/ })).toBeVisible();
  } finally {
    await member.close();
    if (id) await request.delete(`${agents}/${id}`, { headers });
    await request.post(`${rootPath()}/team/delete`, { headers, data: { team_ids: [team_id] } });
  }
}
