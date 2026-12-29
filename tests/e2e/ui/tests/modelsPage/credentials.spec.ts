import { randomUUID } from "node:crypto";
import { test, expect } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";
import { Role, users } from "../../fixtures/users";
import { runWithCleanup } from "../../helpers/roundTrip";

test.describe("Add LLM credential", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH });

  test("rejects a missing name and saves after it is corrected", async ({ page }) => {
    const name = `e2e-credential-${randomUUID()}`;
    const headers = { Authorization: `Bearer ${users[Role.ProxyAdmin].password}` };
    await runWithCleanup(
      async () => {
        await page.goto("/ui");
        await page.getByText("Model Management").click();
        await page.getByRole("tab", { name: "LLM Credentials" }).click();
        await page.getByRole("button", { name: "Add Credential" }).click();

        const modal = page.getByRole("dialog", { name: "Add New Credential" });
        const provider = modal.getByPlaceholder("Select a provider", { exact: true });
        await provider.click();
        await provider.fill("OpenAI");
        await page
          .getByRole("option")
          .filter({ hasText: /^OpenAI$/ })
          .click();
        await modal.locator("#api_key").fill("sk-e2e-create-credential-ABCDEFGHIJKLMNOP");

        const save = modal.getByRole("button", { name: "Add Credential" });
        await save.click();
        await expect(modal.getByText("Credential name is required")).toBeVisible();

        await modal.getByLabel("Credential Name:").fill(name);
        const saved = page.waitForResponse(
          (response) => response.request().method() === "POST" && new URL(response.url()).pathname === "/credentials",
        );
        await save.click();
        const response = await saved;
        expect(response.ok(), `POST /credentials returned ${response.status()}`).toBe(true);
        await expect(modal).toBeHidden();
      },
      async () => {
        const response = await page.request.delete(`/credentials/${name}`, { headers });
        return response.ok() || response.status() === 404;
      },
    );
  });
});

test.describe("Edit LLM credential", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH });

  const masterKey = users[Role.ProxyAdmin].password;
  const SEED_API_KEY = "sk-e2e-credential-ABCDEFGHIJKLMNOP";
  const SEED_API_BASE = "https://api.openai.com/v1";
  const NEW_API_BASE = "https://proxy.e2e.example.com/v1";

  let credentialName: string;

  test.beforeEach(async ({ page }) => {
    credentialName = `e2e-cred-${Date.now()}`;
    const res = await page.request.post("/credentials", {
      headers: { Authorization: `Bearer ${masterKey}` },
      data: {
        credential_name: credentialName,
        credential_values: { api_key: SEED_API_KEY, api_base: SEED_API_BASE },
        credential_info: { custom_llm_provider: "openai" },
      },
    });
    expect(res.ok(), `POST /credentials for ${credentialName}`).toBe(true);
  });

  test.afterEach(async ({ page }) => {
    await page.request.delete(`/credentials/${credentialName}`, {
      headers: { Authorization: `Bearer ${masterKey}` },
    });
  });

  test("changing only the api base does not overwrite the stored api key with its masked value", async ({ page }) => {
    await page.goto("/ui");
    await page.getByText("Model Management").click();
    await page.getByRole("tab", { name: "LLM Credentials" }).click();

    const row = page.locator("tr", { hasText: credentialName });
    await expect(row).toBeVisible({ timeout: 15_000 });
    await row.getByTestId(`credential-actions-${credentialName}`).click();
    await page.getByTestId("credential-action-edit").click();

    const modal = page.getByRole("dialog", { name: "Edit Credential" });
    await expect(modal).toBeVisible({ timeout: 10_000 });

    const apiKeyField = modal.locator("#api_key");
    const apiBaseField = modal.locator("#api_base");
    await expect(apiKeyField).toBeVisible({ timeout: 15_000 });

    await expect(apiKeyField, "form pre-fills the api key with the backend's masked value").toHaveValue(/\*{2,}/);
    await expect(apiKeyField).not.toHaveValue(SEED_API_KEY);

    await apiBaseField.fill(NEW_API_BASE);

    const patchPromise = page.waitForRequest(
      (req) => req.method() === "PATCH" && req.url().includes(`/credentials/${credentialName}`),
    );
    await modal.getByRole("button", { name: "Update Credential" }).click();
    const patchReq = await patchPromise;
    const patchBody = JSON.parse(patchReq.postData() ?? "{}");

    expect(patchBody.credential_values.api_base, "UI sends the edited api base").toBe(NEW_API_BASE);
    expect("api_key" in patchBody.credential_values, "UI must not send the masked api key back on update").toBe(false);

    await expect(page.getByText("Credential updated successfully")).toBeVisible({ timeout: 10_000 });

    const infoRes = await page.request.get(`/credentials/by_name/${credentialName}`, {
      headers: { Authorization: `Bearer ${masterKey}` },
    });
    expect(infoRes.ok()).toBe(true);
    const cred = await infoRes.json();
    expect(cred.credential_values.api_base, "edited api base persisted to the backend").toBe(NEW_API_BASE);
    expect(cred.credential_values.api_key, "a stored api key is still present (returned masked)").toMatch(/\*{2,}/);
  });

  test("an emptied api key blocks the save until a new one is typed", async ({ page }) => {
    await page.goto("/ui");
    await page.getByText("Model Management").click();
    await page.getByRole("tab", { name: "LLM Credentials" }).click();
    await page.getByTestId(`credential-actions-${credentialName}`).click();
    await page.getByTestId("credential-action-edit").click();

    const modal = page.getByRole("dialog", { name: "Edit Credential" });
    const apiKeyField = modal.locator("#api_key");
    await expect(apiKeyField, "form pre-fills the api key with the backend's masked value").toHaveValue(/\*{2,}/);

    const saves: unknown[] = [];
    page.on("request", (request) => {
      if (request.method() === "PATCH" && request.url().includes(`/credentials/${credentialName}`)) {
        saves.push(request.postDataJSON());
      }
    });
    const save = modal.getByRole("button", { name: "Update Credential" });
    await apiKeyField.fill("");
    await save.click();
    await expect(modal.getByText("Required", { exact: true })).toBeVisible();

    const newKey = `e2e-replacement-${randomUUID()}`;
    await apiKeyField.fill(newKey);
    await save.click();
    await expect(page.getByText("Credential updated successfully")).toBeVisible();
    await expect(modal).toBeHidden();

    expect(saves, "only the corrected form is saved").toHaveLength(1);
    expect(saves[0]).toMatchObject({ credential_values: { api_key: newKey } });
  });
});
