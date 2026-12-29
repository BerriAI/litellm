import { test, expect } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { dismissFeedbackPopup } from "../../helpers/navigation";
import { masterKey } from "../../helpers/traffic";

test("the model access group tab shows which teams and keys have a group and links to them", async ({
  page,
  request,
}) => {
  const master = masterKey();
  const headers = { Authorization: `Bearer ${master}` };
  const marker = randomUUID().replaceAll("-", "");
  const group = `ui-group-${marker}`;
  const otherGroup = `ui-group-other-${marker}`;
  const owner = `ui-owner-${marker}`;
  const ownerName = `Owner ${marker}`;

  const post = async (route: string, data: object) => {
    const response = await request.post(route, { headers, data });
    expect(response.status(), `POST ${route}: ${await response.text()}`).toBe(
      200,
    );
    return response.json();
  };

  const modelIds: string[] = [];
  const teamIds: string[] = [];
  const keys: string[] = [];
  const userIds: string[] = [];
  const createTeam = async (name: string, models: readonly string[]) => {
    const alias = `${name}-${marker}`;
    const { team_id } = await post("/team/new", { team_alias: alias, models });
    teamIds.push(team_id);
    return { alias, id: team_id as string };
  };
  const createKey = async (name: string, data: object) => {
    const alias = `${name}-${marker}`;
    const { key } = await post("/key/generate", { key_alias: alias, ...data });
    keys.push(key);
    return alias;
  };

  try {
    for (const accessGroup of [group, otherGroup]) {
      const { model_id } = await post("/model/new", {
        model_name: `model-${accessGroup}`,
        litellm_params: {
          model: "openai/unused",
          api_key: "unused",
          api_base: "http://127.0.0.1:9/v1",
        },
        model_info: { access_groups: [accessGroup] },
      });
      modelIds.push(model_id);
    }
    const { user_id } = await post("/user/new", {
      user_id: owner,
      user_alias: ownerName,
      auto_create_key: false,
    });
    userIds.push(user_id);
    const research = await createTeam("research", [group]);
    const support = await createTeam("support", ["some-model", group]);
    const sales = await createTeam("sales", [otherGroup]);
    const everything = await createTeam("everything", ["all-proxy-models"]);
    const direct = await createKey("direct", {
      models: [group],
      team_id: support.id,
      user_id: owner,
    });
    const inherited = await createKey("inherited", {
      models: ["all-team-models"],
      team_id: research.id,
    });

    await page.goto("/ui/login");
    await page.getByPlaceholder("Enter your username").fill("admin");
    await page.getByPlaceholder("Enter your password").fill(master);
    await page.getByRole("button", { name: "Login", exact: true }).click();
    await expect(page).toHaveURL(
      (url) =>
        url.pathname.startsWith("/ui") && !url.pathname.includes("login"),
    );
    await page.goto("/ui/models-and-endpoints?tab=access-group-budgets");
    await dismissFeedbackPopup(page);

    await page
      .getByRole("button", { name: new RegExp(`actions for ${group}$`) })
      .click();
    await page.getByRole("menuitem", { name: "View teams and keys" }).click();

    const usage = page.getByRole("dialog", {
      name: `Teams and keys with "${group}"`,
    });
    await expect(usage.getByRole("tab", { name: "Teams 2" })).toBeVisible();
    await expect(
      usage.getByRole("link", { name: research.alias }),
    ).toBeVisible();
    await expect(
      usage.getByRole("link", { name: support.alias }),
    ).toBeVisible();
    await expect(usage.getByText(sales.alias)).toHaveCount(0);
    await expect(usage.getByText(everything.alias)).toHaveCount(0);

    await usage.getByRole("tab", { name: "Keys 1" }).click();
    const row = usage.getByRole("row").filter({ hasText: direct });
    await expect(row.getByText(support.alias)).toBeVisible();
    await expect(row.getByText(ownerName)).toBeVisible();
    await expect(usage.getByText(inherited)).toHaveCount(0);

    await usage.getByRole("tab", { name: "Teams 2" }).click();
    await usage.getByRole("link", { name: research.alias }).click();
    await expect(page).toHaveURL(
      (url) =>
        url.pathname.includes("teams") &&
        url.searchParams.get("team") === research.id,
    );

    await page.goBack();
    await expect(
      usage.getByRole("link", { name: research.alias }),
    ).toBeVisible();
    await usage.getByRole("button", { name: "Close" }).click();
    await expect(usage).toHaveCount(0);
    await expect(page).toHaveURL(
      (url) => !url.searchParams.has("access_group_usage"),
    );
  } finally {
    if (keys.length > 0)
      await request.post("/key/delete", { headers, data: { keys } });
    if (teamIds.length > 0)
      await request.post("/team/delete", {
        headers,
        data: { team_ids: teamIds },
      });
    if (userIds.length > 0)
      await request.post("/user/delete", {
        headers,
        data: { user_ids: userIds },
      });
    for (const id of modelIds)
      await request.post("/model/delete", { headers, data: { id } });
  }
});
