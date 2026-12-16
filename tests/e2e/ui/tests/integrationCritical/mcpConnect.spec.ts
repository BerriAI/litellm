import { expect, type Locator, type Page } from "@playwright/test";
import { test } from "../../fixtures/mcpConnect";

test.use({ trace: "off" });

const finish = (page: Page) =>
  page.getByRole("button", { name: "Finish connecting", exact: true });

const beforeConsent = {
  grantReady: false,
  grantAuthMethods: [],
  clientRegistrations: 1,
  vendorRegistrations: 0,
  vendorAuthorizations: 1,
  vendorApprovals: 0,
  vendorExchanges: 0,
  callbacks: [],
  sessionExchangeAttempts: 0,
  sessionExchanges: 0,
  executions: 0,
};
const beforeFinish = {
  ...beforeConsent,
  grantReady: true,
  grantAuthMethods: ["client_secret_post"],
  vendorApprovals: 1,
  vendorExchanges: 1,
};
const code = { outcome: "code", stateMatches: true };
const exchanged = {
  status: 200,
  error: null,
  hasSession: true,
  hasTokenFields: true,
};

async function browserStep<T>(
  label: string,
  action: () => Promise<T>,
): Promise<T> {
  try {
    return await action();
  } catch {
    throw new Error(`Connect browser did not complete: ${label}`);
  }
}

async function signIn(
  page: Page,
  email: string,
  password: string,
): Promise<void> {
  await browserStep("member sign-in", async () => {
    await page.goto("/ui/login");
    await page.getByPlaceholder("Enter your username").fill(email);
    await page.getByPlaceholder("Enter your password").fill(password);
    await page.getByRole("button", { name: "Login", exact: true }).click();
  });
  const identity = page.getByRole("button", { name: /^Account menu/ }).first();
  await expect(identity).toHaveAccessibleName(/Internal User/i);
  await expect(identity).toHaveAccessibleName(
    new RegExp(email.replaceAll(".", "\\.")),
  );
}

async function openAuthorization(page: Page, url: string): Promise<void> {
  await browserStep("open desktop authorization", () => page.goto(url));
}

async function approveVendor(page: Page, issuer: string): Promise<void> {
  await browserStep("approve at the local issuer", async () => {
    await page.waitForURL(
      (url) => url.origin === issuer && url.pathname === "/authorize",
    );
    await page.getByRole("button", { name: "Approve", exact: true }).click();
  });
}

async function readyToFinish(page: Page, server: string): Promise<void> {
  await expect(
    page.getByText(`access to ${server} as you.`, { exact: false }),
  ).toBeVisible();
  await expect(finish(page)).toBeEnabled();
}

function waitForCallback(page: Page, origin: string): Promise<void> {
  return browserStep("reach the desktop callback", () =>
    page.waitForURL(
      (url) => url.origin === origin && url.pathname === "/callback",
    ),
  );
}

function submit(button: Locator, label: string): Promise<void> {
  return browserStep(label, () => button.click());
}

test("a member finishes Connect before the desktop can call the protected tool", async ({
  page,
  connect,
}) => {
  const { command, member } = connect;
  await signIn(page, member.email, member.password);
  const desktop = await command("start");
  await openAuthorization(page, desktop.authorizationUrl);
  await expect(
    page.getByRole("heading", { name: "Allow tool access?" }),
  ).toBeVisible();
  expect(await command("observe")).toEqual(beforeConsent);
  await approveVendor(page, member.issuer);
  await readyToFinish(page, member.server);
  expect(await command("observe")).toEqual(beforeFinish);

  await Promise.all([
    waitForCallback(page, desktop.callbackOrigin),
    submit(finish(page), "Finish connecting"),
  ]);
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
  });
  expect(await command("exchange")).toEqual(exchanged);
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
    sessionExchangeAttempts: 1,
    sessionExchanges: 1,
  });
  expect(await command("call")).toEqual({
    result: `${member.server}: 42`,
    sessionOrdinal: 1,
  });
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
    sessionExchangeAttempts: 1,
    sessionExchanges: 1,
    executions: 1,
  });
});

test("a desktop code from Finish does not create a session when exchange is rejected", async ({
  page,
  connect,
}) => {
  const { command, member } = connect;
  await signIn(page, member.email, member.password);
  const desktop = await command("start");
  await openAuthorization(page, desktop.authorizationUrl);
  await approveVendor(page, member.issuer);
  await readyToFinish(page, member.server);
  expect(await command("observe")).toEqual(beforeFinish);

  await Promise.all([
    waitForCallback(page, desktop.callbackOrigin),
    submit(finish(page), "Finish connecting"),
  ]);
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
  });
  expect(await command("reject")).toEqual({
    status: 400,
    error: "invalid_grant",
    hasSession: false,
    hasTokenFields: false,
  });
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
    sessionExchangeAttempts: 1,
  });
});

test("Cancel after provider consent denies the original desktop request without issuing a code", async ({
  page,
  connect,
}) => {
  const { command, member } = connect;
  await signIn(page, member.email, member.password);
  const desktop = await command("start");
  await openAuthorization(page, desktop.authorizationUrl);
  await approveVendor(page, member.issuer);
  await readyToFinish(page, member.server);
  expect(await command("observe")).toEqual(beforeFinish);

  const cancel = page.getByRole("button", { name: "Cancel", exact: true });
  await Promise.all([
    waitForCallback(page, desktop.callbackOrigin),
    submit(cancel, "Cancel"),
  ]);
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [{ outcome: "access_denied", stateMatches: true }],
  });
});

test("reconnecting the same member requires a new Finish without another provider exchange", async ({
  page,
  connect,
}) => {
  const { command, member } = connect;
  await signIn(page, member.email, member.password);
  const first = await command("start");
  await openAuthorization(page, first.authorizationUrl);
  await approveVendor(page, member.issuer);
  await readyToFinish(page, member.server);
  expect(await command("observe")).toEqual(beforeFinish);
  await Promise.all([
    waitForCallback(page, first.callbackOrigin),
    submit(finish(page), "Finish connecting"),
  ]);
  expect(await command("observe")).toEqual({
    ...beforeFinish,
    callbacks: [code],
  });
  expect(await command("exchange")).toEqual(exchanged);

  const second = await command("start");
  expect(second.freshState).toBe(true);
  await openAuthorization(page, second.authorizationUrl);
  await readyToFinish(page, member.server);
  const beforeSecondFinish = {
    ...beforeFinish,
    clientRegistrations: 2,
    callbacks: [code],
    sessionExchangeAttempts: 1,
    sessionExchanges: 1,
  };
  expect(await command("observe")).toEqual(beforeSecondFinish);
  await Promise.all([
    waitForCallback(page, second.callbackOrigin),
    submit(finish(page), "Finish connecting again"),
  ]);
  expect(await command("observe")).toEqual({
    ...beforeSecondFinish,
    callbacks: [code, code],
  });
  expect(await command("exchange")).toEqual(exchanged);
  expect(await command("call")).toEqual({
    result: `${member.server}: 42`,
    sessionOrdinal: 2,
  });
  expect(await command("observe")).toEqual({
    ...beforeSecondFinish,
    callbacks: [code, code],
    sessionExchangeAttempts: 2,
    sessionExchanges: 2,
    executions: 1,
  });
});
