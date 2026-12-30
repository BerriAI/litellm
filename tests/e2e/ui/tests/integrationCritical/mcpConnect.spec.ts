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

const serverSwitch = (page: Page, alias: string) =>
  page.getByRole("switch", {
    name: `Include ${alias} in this connection`,
    exact: true,
  });

async function waitForSelectableAggregate(
  page: Page,
  firstAlias: string,
  secondAlias: string,
): Promise<void> {
  await expect(
    page.getByText("Turn off the ones it should not use", { exact: false }),
  ).toBeVisible();
  await expect(serverSwitch(page, firstAlias)).toBeChecked();
  await expect(serverSwitch(page, secondAlias)).toBeChecked();
  await expect(finish(page)).toBeEnabled();
}

async function connectAggregateServer(
  page: Page,
  alias: string,
  issuer: string,
): Promise<void> {
  await submit(page.getByText(alias, { exact: true }), `Open ${alias} details`);
  const connectButton = page.getByRole("button", {
    name: "Connect",
    exact: true,
  });
  await expect(connectButton).toBeVisible();
  await submit(connectButton, `Connect ${alias}`);
  await approveVendor(page, issuer);
  await browserStep(`return from ${alias} authorization`, () =>
    page.waitForURL((url) => url.pathname.startsWith("/ui/connect")),
  );
  await expect(serverSwitch(page, alias)).toBeVisible();
}

async function turnOffEveryOtherSwitch(
  page: Page,
  excludedAliases: readonly string[],
): Promise<void> {
  const excludedLabels = new Set(
    excludedAliases.map((alias) => `Include ${alias} in this connection`),
  );
  const switches = page.getByRole("switch");
  const count = await switches.count();
  for (let index = 0; index < count; index += 1) {
    const toggle = switches.nth(index);
    const label = (await toggle.getAttribute("aria-label")) ?? "";
    if (excludedLabels.has(label)) continue;
    if ((await toggle.getAttribute("aria-checked")) === "true") {
      await submit(toggle, `Turn off ${label}`);
      await expect(toggle).not.toBeChecked();
    }
  }
}

async function finishAndCaptureSubmittedServers(
  page: Page,
  callbackOrigin: string,
  label: string,
): Promise<string[]> {
  const [request] = await Promise.all([
    page.waitForRequest(
      (req) =>
        req.method() === "POST" &&
        new URL(req.url()).pathname === "/authorize/complete",
    ),
    waitForCallback(page, callbackOrigin),
    submit(finish(page), label),
  ]);
  return new URLSearchParams(request.postData() ?? "").getAll("server");
}

test("aggregate Connect narrows the session to the selected server and disables Finish when all are off", async ({
  page,
  aggregateConnect,
}) => {
  const { command, member } = aggregateConnect;
  const [firstServer, secondServer] = member.servers;
  await signIn(page, member.email, member.password);

  const allOnFlow = await command("start");
  await openAuthorization(page, allOnFlow.authorizationUrl);
  await waitForSelectableAggregate(page, firstServer.alias, secondServer.alias);
  await connectAggregateServer(page, firstServer.alias, firstServer.issuer);
  await connectAggregateServer(page, secondServer.alias, secondServer.issuer);
  await waitForSelectableAggregate(page, firstServer.alias, secondServer.alias);

  const bothConnected = {
    grantsReady: [true, true],
    vendorRegistrations: [0, 0],
    vendorAuthorizations: [1, 1],
    vendorApprovals: [1, 1],
    vendorExchanges: [1, 1],
    clientRegistrations: 1,
    callbacks: [],
    sessionExchangeAttempts: 0,
    sessionExchanges: 0,
    executions: [0, 0],
  };
  expect(await command("observe")).toEqual(bothConnected);

  const allOnSubmitted = await finishAndCaptureSubmittedServers(
    page,
    allOnFlow.callbackOrigin,
    "Finish connecting all on",
  );
  expect(allOnSubmitted).toEqual([]);
  expect(await command("exchange")).toEqual(exchanged);
  const allOnSecondCall = await command("call:1");
  expect(allOnSecondCall.isError).toBe(false);
  expect(allOnSecondCall.result).toBe(`${secondServer.alias}: 42`);
  expect(allOnSecondCall.sessionOrdinal).toBe(1);
  expect(allOnSecondCall.tools).toEqual(
    expect.arrayContaining([
      `${firstServer.alias}-add`,
      `${secondServer.alias}-add`,
    ]),
  );
  expect(await command("observe")).toEqual({
    ...bothConnected,
    callbacks: [code],
    sessionExchangeAttempts: 1,
    sessionExchanges: 1,
    executions: [0, 1],
  });

  const narrowedFlow = await command("start");
  expect(narrowedFlow.freshState).toBe(true);
  await openAuthorization(page, narrowedFlow.authorizationUrl);
  await waitForSelectableAggregate(page, firstServer.alias, secondServer.alias);

  await submit(serverSwitch(page, secondServer.alias), "Turn server B off");
  await expect(serverSwitch(page, secondServer.alias)).not.toBeChecked();
  await expect(serverSwitch(page, firstServer.alias)).toBeChecked();
  await expect(finish(page)).toBeEnabled();

  await turnOffEveryOtherSwitch(page, [firstServer.alias, secondServer.alias]);
  await submit(serverSwitch(page, firstServer.alias), "Turn server A off");
  await expect(serverSwitch(page, firstServer.alias)).not.toBeChecked();
  await expect(finish(page)).toBeDisabled();
  await expect(
    page.getByText("Turn on at least one server to finish connecting.", {
      exact: true,
    }),
  ).toBeVisible();

  await submit(serverSwitch(page, firstServer.alias), "Turn server A back on");
  await expect(serverSwitch(page, firstServer.alias)).toBeChecked();
  await expect(serverSwitch(page, secondServer.alias)).not.toBeChecked();
  await expect(finish(page)).toBeEnabled();

  const narrowedSubmitted = await finishAndCaptureSubmittedServers(
    page,
    narrowedFlow.callbackOrigin,
    "Finish connecting narrowed",
  );
  expect(narrowedSubmitted).toEqual([firstServer.id]);
  expect(await command("exchange")).toEqual(exchanged);

  const narrowedFirstCall = await command("call:0");
  expect(narrowedFirstCall).toEqual({
    tools: [`${firstServer.alias}-add`],
    isError: false,
    result: `${firstServer.alias}: 42`,
    sessionOrdinal: 2,
  });

  const narrowedSecondCall = await command("call:1");
  expect(narrowedSecondCall.tools).toEqual([`${firstServer.alias}-add`]);
  expect(narrowedSecondCall.isError).toBe(true);
  expect(narrowedSecondCall.sessionOrdinal).toBe(2);

  expect(await command("observe")).toEqual({
    ...bothConnected,
    clientRegistrations: 2,
    callbacks: [code, code],
    sessionExchangeAttempts: 2,
    sessionExchanges: 2,
    executions: [1, 1],
  });
});
