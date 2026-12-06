import { hasAllModelsSentinel } from "@/components/key_team_helpers/fetch_available_models_team_key";
import type { Team } from "@/components/key_team_helpers/key_list";
import { gatewayApiClient, userGetInfoV2 } from "@/components/networking";
import { productNames } from "@/i18n/untranslated/productNames";

export const catalogFilename = "litellm-models.json";
export const clients = ["codex", "codexDesktop", "claudeCode", "claudeDesktop"] as const;
export type Client = (typeof clients)[number];

export const setupGuide = {
  codex: "codex_cli",
  codexDesktop: "codex_chatgpt_desktop",
  claudeCode: "claude_code",
  claudeDesktop: "claude_desktop",
} as const;

type ModelList = { data: { id: string; mode?: string }[] };

export async function verifiedPersonalModels(accessToken: string, userId: string, teams: Team[], signal: AbortSignal) {
  const user = await userGetInfoV2(accessToken);
  const grants = user.models;
  if (
    user.user_id !== userId ||
    !grants?.length ||
    grants.some(
      (name) =>
        !name || name.includes("*") || ["no-default-models", "all-team-models", "all-proxy-models"].includes(name),
    )
  )
    return null;

  const activeTeams = teams.filter((team) => !team.blocked && user.teams?.includes(team.team_id));
  const team =
    activeTeams.find((team) => grants.every((id) => team.models?.includes(id))) ??
    activeTeams.find(({ models }) => models && (models.length === 0 || hasAllModelsSentinel(models))) ??
    activeTeams[0];
  if (!team) return null;

  const options = { accessToken, signal };
  const [allowed, groups] = await Promise.all([
    gatewayApiClient.get<ModelList>("/v1/models", {
      ...options,
      query: { team_id: team.team_id, return_wildcard_routes: false },
    }),
    gatewayApiClient.get<ModelList>("/v1/models", {
      ...options,
      query: { include_model_access_groups: true, only_model_access_groups: true },
    }),
  ]);
  const allowedIds = new Set(allowed.data.map((model) => model.id));
  const groupNames = new Set(groups.data.map((model) => model.id));
  return grants.every((id) => allowedIds.has(id) && !groupNames.has(id)) ? grants : null;
}

export async function listClientModels(
  client: Client,
  accessToken: string,
  scope: { teamId?: string; personal?: string[] },
  signal: AbortSignal,
): Promise<{ names: string[]; catalog: string | null }> {
  const { teamId, personal } = scope;
  const matchesScope = (name: string) => !personal || personal.includes(name);
  const query = { team_id: teamId, return_wildcard_routes: false };
  if (client === "codex" || client === "codexDesktop") {
    return gatewayApiClient
      .get<{ models: { slug: string }[] }>("/v1/models", {
        accessToken,
        signal,
        query: { ...query, client_version: "0.166.0" },
      })
      .then((catalog) => {
        const models = catalog.models.filter((model) => matchesScope(model.slug));
        return { names: models.map((model) => model.slug), catalog: JSON.stringify({ ...catalog, models }) };
      });
  }
  return gatewayApiClient.get<ModelList>("/v1/models", { accessToken, signal, query }).then(({ data }) => {
    const chatModels = data.filter(({ mode }) => !mode || mode === "chat" || mode === "responses");
    const names = chatModels.map(({ id }) => id).filter((id) => !id.includes("*") && matchesScope(id));
    return {
      names,
      catalog: null,
    };
  });
}

export function configurationFile(client: Client, gateway: string, model: string, personal?: string[]) {
  const root = gateway.replace(/\/+$/, "");
  if (client === "claudeDesktop") {
    return {
      name: "claude-desktop.json",
      text: JSON.stringify(
        {
          ...(personal && { models: { discoveryEnabled: false, list: personal } }),
          inference: {
            provider: "gateway",
            baseUrl: root,
            credential: { kind: "static", authScheme: "bearer" },
          },
        },
        null,
        2,
      ),
    };
  }
  if (client === "claudeCode") {
    return {
      name: "settings.json",
      text: JSON.stringify(
        {
          ...(personal && { availableModels: personal }),
          env: {
            ANTHROPIC_BASE_URL: root,
            ANTHROPIC_MODEL: model,
            CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: personal ? "0" : "1",
          },
        },
        null,
        2,
      ),
    };
  }
  return {
    name: "config.toml",
    text: [
      `model = ${JSON.stringify(model)}`,
      'model_provider = "litellm"',
      "",
      ...(personal ? [`model_catalog_json = "${catalogFilename}"`] : ["[features]", "api_key_model_discovery = true"]),
      "",
      "[model_providers.litellm]",
      `name = "${productNames.liteLLM}"`,
      `base_url = ${JSON.stringify(root + "/v1")}`,
      ...(personal ? [] : [`model_catalog_url = ${JSON.stringify(root + "/v1/models")}`]),
      'env_key = "LITELLM_API_KEY"',
      'wire_api = "responses"',
    ].join("\n"),
  };
}
