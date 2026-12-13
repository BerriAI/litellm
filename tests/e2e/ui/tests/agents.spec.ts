import { expect, test, type APIRequestContext, type Page as BrowserPage } from "@playwright/test";
import {
  ADMIN_STORAGE_PATH,
  ADMIN_VIEWER_STORAGE_PATH,
  E2E_TEAM_KEYGEN_ALIAS,
  INTERNAL_USER_STORAGE_PATH,
} from "../constants";
import { Page } from "../fixtures/pages";
import { navigateToPage } from "../helpers/navigation";
import { masterKey, rootPath, uniqueSuffix } from "../helpers/traffic";

test.use({ storageState: ADMIN_STORAGE_PATH });

async function chooseProposalTeam(page: BrowserPage) {
  await page.getByRole("combobox", { name: "Team", exact: true }).click();
  await page.getByRole("option", { name: E2E_TEAM_KEYGEN_ALIAS, exact: true }).click();
}

async function review(page: BrowserPage, name: string) {
  await navigateToPage(page, Page.Agents);
  await page.getByRole("button", { name: `Review ${name}`, exact: true }).click();
  await expect(page.getByText(JSON.stringify(name), { exact: true })).toBeVisible();
}

async function openLiveAgent(page: BrowserPage, name: string) {
  const row = page.getByRole("row").filter({ has: page.getByRole("cell", { name, exact: true }) });
  const id = row.getByRole("button", { name: /^[\da-f-]{36}$/i });
  // A different worker can serve the list before it sees the new agent.
  await expect(async () => {
    if (!(await id.isVisible())) await page.reload();
    await expect(id).toBeVisible({ timeout: 3000 });
  }).toPass({ timeout: 90_000 });
  await id.click();
}

test("Members see decisions after refresh and can withdraw a revised proposal", async ({
  browser,
  page: admin,
  request,
}) => {
  const author = await browser.newPage({
    storageState: INTERNAL_USER_STORAGE_PATH,
  });
  const viewer = await browser.newPage({
    storageState: ADMIN_VIEWER_STORAGE_PATH,
  });
  const name = `e2e_proposal_${uniqueSuffix().replaceAll("-", "_")}`;
  const renamed = `${name}_renamed`;
  const history = (agent: string) =>
    author.getByRole("row").filter({ has: author.getByRole("cell", { name: agent, exact: true }) });
  const submitRename = async (newName: string) => {
    await author.getByRole("tab", { name: "Settings", exact: true }).click();
    await author.getByRole("button", { name: "Edit Settings" }).click();
    await author.getByLabel("Agent Name", { exact: true }).fill(newName);
    await chooseProposalTeam(author);
    await author.getByRole("button", { name: "Propose Changes" }).click();
    await expect(author.getByText(/Change proposed\. An admin will review/)).toBeVisible();
    await navigateToPage(author, Page.Agents);
    await expect(history(newName)).toContainText("Waiting for review");
  };

  try {
    await navigateToPage(author, Page.Agents);
    await author.getByRole("button", { name: "Propose New Agent" }).click();
    const wizard = author.getByRole("dialog", { name: "Propose New Agent" });
    await wizard.getByLabel("Agent Name", { exact: true }).fill(name);
    await wizard.getByLabel("Display Name", { exact: true }).fill(name);
    await wizard.getByLabel("Description", { exact: true }).fill("Team proposal");
    await chooseProposalTeam(author);
    await wizard.getByRole("button", { name: /^Next/ }).click();
    await wizard.getByRole("button", { name: /^Propose Agent/ }).click();
    await wizard.getByRole("button", { name: "Done", exact: true }).click();
    await expect(history(name)).toContainText("Waiting for review");

    await review(viewer, name);
    await expect(viewer.getByRole("button", { name: /^(Deploy|Reject)$/ })).toHaveCount(0);
    await review(admin, name);
    await admin.getByRole("button", { name: "Deploy", exact: true }).click();
    await expect(admin.getByRole("button", { name: `Review ${name}` })).toHaveCount(0);
    await author.reload();
    await expect(history(name).filter({ hasText: "Deployed" })).toContainText("Version 1");
    await openLiveAgent(author, name);
    await submitRename(renamed);

    await review(admin, renamed);
    await admin.getByRole("button", { name: "Reject", exact: true }).click();
    await admin.getByLabel(`Note for ${renamed}`).fill("Choose a shorter name");
    await admin.getByRole("button", { name: "Confirm rejection" }).click();
    await expect(admin.getByRole("button", { name: `Review ${renamed}` })).toHaveCount(0);
    await author.reload();
    await expect(history(renamed)).toContainText("Rejected");
    await expect(history(renamed)).toContainText("Choose a shorter name");
    await history(renamed).getByRole("button", { name: /again/ }).click();
    const revised = `${name}_v2`;
    await submitRename(revised);
    await history(revised)
      .getByRole("button", { name: /Withdraw/ })
      .click();
    await expect(history(revised)).toContainText("Withdrawn");
    await author.reload();
    await expect(history(revised)).toContainText("Withdrawn");
  } finally {
    await author.close();
    await viewer.close();
    await deleteAgents(request, [name]);
  }
});

test("Creates an agent and saves its new name", async ({ page, request }) => {
  const name = `e2e_agent_${uniqueSuffix().replaceAll("-", "_")}`;
  const renamed = `${name}_renamed`;
  try {
    await navigateToPage(page, Page.Agents);
    await page.getByRole("button", { name: "Add New Agent" }).click();
    const wizard = page.getByRole("dialog", { name: "Add New Agent" });
    await wizard.getByLabel("Agent Name", { exact: true }).fill(name);
    await wizard.getByLabel("Display Name", { exact: true }).fill(name);
    await wizard.getByLabel("Description", { exact: true }).fill("Agent created by the dashboard browser test");
    for (let step = 0; step < 3; step++) {
      await wizard.getByRole("button", { name: /^Next/ }).click();
    }
    await wizard.getByRole("button", { name: /Skip for now/ }).click();
    await wizard.getByRole("button", { name: /^Create Agent/ }).click();
    await wizard.getByRole("button", { name: "Done", exact: true }).click();

    await openLiveAgent(page, name);
    await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();

    await page.getByRole("tab", { name: "Settings", exact: true }).click();
    await page.getByRole("button", { name: "Edit Settings", exact: true }).click();
    await page.getByLabel("Agent Name", { exact: true }).fill(renamed);
    await page.getByRole("button", { name: "Save Changes", exact: true }).click();
    await expect(page.getByRole("heading", { name: renamed, exact: true })).toBeVisible();
  } finally {
    await deleteAgents(request, [name, renamed]);
  }
});

async function deleteAgents(request: APIRequestContext, names: string[]) {
  const url = `${rootPath()}/v1/agents`;
  const headers = { Authorization: `Bearer ${masterKey()}` };
  const response = await request.get(url, { headers, params: { health_check: "false" } });
  if (response.ok()) {
    const agents: { agent_id: string; agent_name: string }[] = await response.json();
    for (const agent of agents.filter(({ agent_name }) => names.includes(agent_name))) {
      await request.delete(`${url}/${agent.agent_id}`, { headers });
    }
  }
}
