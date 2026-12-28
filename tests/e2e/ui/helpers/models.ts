import { expect, type Page as PlaywrightPage } from "@playwright/test";
import { Page } from "../fixtures/pages";
import { navigateToPage } from "./navigation";

export async function openAddModel(page: PlaywrightPage): Promise<void> {
  await navigateToPage(page, Page.Models);
  await page.getByRole("button", { name: "Add Model", exact: true }).click();
}

export async function openModelDetail(
  page: PlaywrightPage,
  { modelId, modelName }: { readonly modelId: string; readonly modelName: string },
): Promise<void> {
  await navigateToPage(page, Page.Models);
  await page.getByPlaceholder("Search model names").fill(modelName);
  const deployment = page.getByTestId(`model-information-${modelId}`);
  await expect(deployment, `the Models table lists ${modelName}`).toBeVisible({ timeout: 15_000 });
  await deployment.getByRole("button").click();
  await expect(page.getByText("Back to Models").first()).toBeVisible({ timeout: 15_000 });
}

export async function showModelsColumn(page: PlaywrightPage, column: string): Promise<void> {
  await page.getByRole("button", { name: "Columns", exact: true }).click();
  const option = page.getByRole("menuitemcheckbox", { name: column, exact: true });
  await option.click();
  await expect(option).toBeChecked();
  await page.keyboard.press("Escape");
  await expect(option).toBeHidden();
}
