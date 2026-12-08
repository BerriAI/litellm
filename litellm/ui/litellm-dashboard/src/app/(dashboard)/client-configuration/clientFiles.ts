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

type ModelList = { data: { id: string; mode?: string; max_input_tokens?: number }[] };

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

export type ClientModel = { id: string; contextWindow?: number; maxContextWindow?: number };
type CodexCatalog = { models: { slug: string; context_window?: number; max_context_window?: number }[] };
export type ClientModels = { models: ClientModel[]; catalog?: CodexCatalog };

export async function listClientModels(
  client: Client,
  accessToken: string,
  scope: { teamId?: string; personal?: string[] },
  signal: AbortSignal,
): Promise<ClientModels> {
  const matchesScope = (name: string) => !scope.personal || scope.personal.includes(name);
  const query = { team_id: scope.teamId, return_wildcard_routes: false };
  if (client === "codex" || client === "codexDesktop") {
    const catalog = await gatewayApiClient.get<CodexCatalog>("/v1/models", {
      accessToken,
      signal,
      query: { ...query, client_version: "0.166.0" },
    });
    const entries = catalog.models.filter((model) => matchesScope(model.slug));
    return {
      models: entries.map((row) => ({
        id: row.slug,
        contextWindow: row.context_window,
        maxContextWindow: row.max_context_window,
      })),
      catalog: { ...catalog, models: entries },
    };
  }
  const { data } = await gatewayApiClient.get<ModelList>("/v1/models", { accessToken, signal, query });
  const chatModels = data.filter(({ mode }) => !mode || mode === "chat" || mode === "responses");
  return {
    models: chatModels
      .filter(({ id }) => !id.includes("*") && matchesScope(id))
      .map((row) => ({ id: row.id, contextWindow: row.max_input_tokens })),
  };
}

export function copyCatalog(catalog: CodexCatalog, selected?: Set<string>) {
  if (!selected) return JSON.stringify(catalog);
  return JSON.stringify({ ...catalog, models: catalog.models.filter((model) => selected.has(model.slug)) });
}

function claudeContextSettings(models: ClientModel[]) {
  const window = models[0]?.contextWindow;
  const validWindow = window !== undefined && Number.isSafeInteger(window) && window > 0;
  const sharedWindow = validWindow && models.every((row) => row.contextWindow === window) ? window : undefined;
  const entries = models.map(({ id, contextWindow }) => [id.replace(/\[1m\]$/i, ""), contextWindow] as const);
  const limits = new Map(entries);
  const conflicting = new Set(entries.filter(([id, limit]) => limits.get(id) !== limit).map(([id]) => id));
  const consistentLimits = Array.from(limits).filter(([id]) => !conflicting.has(id));
  const settings = consistentLimits.flatMap(([id, limit]) =>
    limit && Number.isSafeInteger(limit) && limit >= 100_000 ? [[id, { autoCompactWindow: limit }] as const] : [],
  );
  return {
    env: sharedWindow ? { CLAUDE_CODE_MAX_CONTEXT_TOKENS: String(sharedWindow) } : undefined,
    modelSettings: settings.length ? Object.fromEntries(settings) : undefined,
  };
}

export function configurationFile(client: Client, gateway: string, model: string, fixedModels?: ClientModel[]) {
  const root = gateway.replace(/\/+$/, "");
  if (client === "claudeDesktop") {
    return {
      name: "claude-desktop.json",
      text: JSON.stringify(
        {
          ...(fixedModels && {
            models: {
              discoveryEnabled: false,
              list: fixedModels.map(({ id, contextWindow }) =>
                contextWindow && contextWindow >= 1_000_000 ? { name: id, supports1m: true } : id,
              ),
            },
          }),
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
    const context = claudeContextSettings(fixedModels ?? []);
    return {
      name: "settings.json",
      text: JSON.stringify(
        {
          ...(fixedModels && {
            modelSettings: context.modelSettings,
            availableModels: fixedModels.map(({ id }) => id),
            modelPicker: { replaceBuiltInOptions: true, options: fixedModels.map(({ id }) => ({ model: id })) },
          }),
          env: {
            ...context.env,
            ANTHROPIC_BASE_URL: root,
            ANTHROPIC_MODEL: model,
            CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: fixedModels ? "0" : "1",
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
      ...(fixedModels
        ? [`model_catalog_json = "${catalogFilename}"`]
        : ["[features]", "api_key_model_discovery = true"]),
      "",
      "[model_providers.litellm]",
      `name = "${productNames.liteLLM}"`,
      `base_url = ${JSON.stringify(root + "/v1")}`,
      ...(fixedModels ? [] : [`model_catalog_url = ${JSON.stringify(root + "/v1/models")}`]),
      'env_key = "LITELLM_API_KEY"',
      'wire_api = "responses"',
    ].join("\n"),
  };
}
