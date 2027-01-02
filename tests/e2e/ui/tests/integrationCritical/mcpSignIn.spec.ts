import { expect, type Page } from "@playwright/test";
import {
  DENIED,
  permissions,
  SIGN_IN_NEEDED,
  SIGNED_IN,
  test,
  type App,
  type McpServerUnderTest,
  type Member,
} from "../../fixtures/mcpSignIn";
import { logInThroughLoginPage } from "../../helpers/userOnboarding";

// A trace would keep tokens, codes and cookies.
test.use({ trace: "off" });

const approve = (page: Page) => page.getByRole("button", { name: "Approve" });
const finish = (page: Page) => page.getByRole("button", { name: "Finish connecting" });

/** Sizes only, so a failure never prints a cookie's value. */
const stateCookieSizes = async (page: Page): Promise<number[]> =>
  (await page.context().cookies())
    .filter((cookie) => cookie.name.startsWith("mcp_oauth_state_"))
    .map((cookie) => cookie.name.length + cookie.value.length);

const logIn = (page: Page, member: Member) => logInThroughLoginPage(page, member.email, member.password);

async function approveAndFinish(page: Page, app: App, answer: number): Promise<void> {
  await approve(page).click();
  await finish(page).click();
  expect(await app.cameBack(page)).toEqual(SIGNED_IN);
  expect(await app.call()).toEqual({ answer });
}

async function connect(page: Page, app: App, answer: number): Promise<void> {
  await page.goto(await app.signInUrl());
  await approveAndFinish(page, app, answer);
}

/** The gateway learns that the provider dropped a sign-in only when a tool call fails on it. */
async function expireSignIn(server: McpServerUnderTest, app: App): Promise<void> {
  server.provider.expireSignIns();
  expect(await app.call()).toBe(SIGN_IN_NEEDED);
}

test("a signed-out member connects, then reconnects with all 300 granted permissions", async ({
  page,
  addServer,
  addMember,
  addApp,
}) => {
  const server = await addServer(300);
  const member = await addMember(server);
  const app = await addApp(server);

  await page.goto(await app.signInUrl());
  await page.getByPlaceholder("Enter your username").fill(member.email);
  await page.getByPlaceholder("Enter your password").fill(member.password);
  await page.getByRole("button", { name: "Login", exact: true }).click();
  await approveAndFinish(page, app, 300);

  await expireSignIn(server, app);
  const again = await addApp(server);
  await page.goto(await again.signInUrl());
  await expect(approve(page)).toBeVisible();
  const held = await stateCookieSizes(page);
  expect(held).toHaveLength(1);
  expect(held[0]).toBeLessThanOrEqual(4096);
  expect([...server.provider.asked.at(-1)!].sort()).toEqual(permissions(300));
  await approveAndFinish(page, again, 300);
  expect(await stateCookieSizes(page)).toEqual([]);
});

test("the browser returns to the app for every permission count around the cookie limit", async ({
  page,
  addServer,
  addApp,
}) => {
  const server = await addServer(300);
  const app = await addApp(server);
  const openSignIn = async (count: number): Promise<number> => {
    await page.context().clearCookies();
    await page.goto(app.authorizeUrl(permissions(count)));
    await expect(approve(page)).toBeVisible();
    const held = await stateCookieSizes(page);
    expect(held, `the browser must hold the sign-in cookie for ${count} permissions`).toHaveLength(1);
    return held[0];
  };

  // More permissions make a bigger cookie until the gateway keeps them elsewhere; find where that starts.
  const movedSize = await openSignIn(300);
  let inline = 1;
  let moved = 300;
  while (moved - inline > 1) {
    const middle = Math.floor((inline + moved) / 2);
    if ((await openSignIn(middle)) > movedSize) inline = middle;
    else moved = middle;
  }

  const counts = [1, inline - 2, inline - 1, inline, moved, moved + 1, 300].filter((count) => count > 0);
  for (const count of new Set(counts)) {
    await openSignIn(count);
    expect([...server.provider.asked.at(-1)!].sort()).toEqual(permissions(count));
    await approve(page).click();
    expect(await app.cameBack(page), `${count} permissions`).toEqual(SIGNED_IN);
    expect(await stateCookieSizes(page)).toEqual([]);
  }
});

test("denying at the provider still lets the member reconnect", async ({ page, addServer, addMember, addApp }) => {
  const server = await addServer(300);
  await logIn(page, await addMember(server));
  const app = await addApp(server);
  await connect(page, app, 300);
  await expireSignIn(server, app);

  const again = await addApp(server);
  await page.goto(await again.signInUrl());
  await page.getByRole("button", { name: "Deny" }).click();
  const retry = page.getByRole("button", { name: "Connect", exact: true });
  await expect(retry).toBeEnabled();
  expect(again.answers).toBe(0);
  await retry.click();
  await approveAndFinish(page, again, 300);
  expect([...server.provider.asked.at(-1)!].sort()).toEqual(permissions(300));
});

test("Cancel on the Connect page tells the app access was denied", async ({ page, addServer, addMember, addApp }) => {
  const server = await addServer(5);
  await logIn(page, await addMember(server));
  const app = await addApp(server);
  await page.goto(await app.signInUrl());
  await approve(page).click();
  await expect(finish(page)).toBeEnabled();

  await page.getByRole("button", { name: "Cancel", exact: true }).click();

  expect(await app.cameBack(page)).toEqual(DENIED);
  expect(await app.call()).toBe(SIGN_IN_NEEDED);
});

test("two reconnects open at once each return to their own app", async ({
  page,
  context,
  addServer,
  addMember,
  addApp,
}) => {
  const large = await addServer(300);
  const small = await addServer(5);
  await logIn(page, await addMember(large, small));
  const oldLargeApp = await addApp(large);
  const oldSmallApp = await addApp(small);
  await connect(page, oldLargeApp, 300);
  await connect(page, oldSmallApp, 5);
  await expireSignIn(large, oldLargeApp);
  await expireSignIn(small, oldSmallApp);

  const largeApp = await addApp(large);
  const smallApp = await addApp(small);
  const otherTab = await context.newPage();
  await page.goto(await largeApp.signInUrl());
  await expect(approve(page)).toBeVisible();
  await otherTab.goto(await smallApp.signInUrl());
  await expect(approve(otherTab)).toBeVisible();
  await approveAndFinish(otherTab, smallApp, 5);
  await approveAndFinish(page, largeApp, 300);
});

test("a second app needs Finish but no new provider sign-in", async ({ page, addServer, addMember, addApp }) => {
  const server = await addServer(300);
  await logIn(page, await addMember(server));
  await connect(page, await addApp(server), 300);
  const providerVisits = server.provider.asked.length;

  const second = await addApp(server);
  const completions: string[] = [];
  page.on("request", (request) => {
    if (new URL(request.url()).pathname.endsWith("/authorize/complete")) completions.push(request.method());
  });
  await page.goto(await second.signInUrl());
  await expect(finish(page)).toBeVisible();
  await expect(finish(page)).toBeEnabled();
  expect(completions, "the page must not finish by itself").toEqual([]);
  expect(second.answers).toBe(0);
  await finish(page).click();

  expect(await second.cameBack(page)).toEqual(SIGNED_IN);
  expect(completions).toHaveLength(1);
  expect(second.answers).toBe(1);
  expect(server.provider.asked).toHaveLength(providerVisits);
  expect(await second.call()).toEqual({ answer: 300 });
});
