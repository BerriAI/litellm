import { gatewayApiClient } from "@/components/networking";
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

export async function listClientModels(
  client: Client,
  accessToken: string,
  teamId: string | undefined,
  signal: AbortSignal,
): Promise<{ names: string[]; catalog: string | null }> {
  const query = { team_id: teamId, return_wildcard_routes: false };
  if (client === "codex" || client === "codexDesktop") {
    return gatewayApiClient
      .get<{ models: { slug: string }[] }>("/v1/models", {
        accessToken,
        signal,
        query: { ...query, client_version: "0.166.0" },
      })
      .then((catalog) => ({ names: catalog.models.map((model) => model.slug), catalog: JSON.stringify(catalog) }));
  }
  return gatewayApiClient
    .get<{ data: { id: string; mode?: string }[] }>("/v1/models", { accessToken, signal, query })
    .then(({ data }) => {
      const chatModels = data.filter(({ mode }) => !mode || mode === "chat" || mode === "responses");
      const names = chatModels.map(({ id }) => id).filter((id) => !id.includes("*"));
      return {
        names: client === "claudeDesktop" ? names.filter((id) => /claude|anthropic/i.test(id)) : names,
        catalog: null,
      };
    });
}

export function configurationFile(client: Client, gateway: string, model: string) {
  const root = gateway.replace(/\/+$/, "");
  if (client === "claudeDesktop") {
    return {
      name: "claude-desktop.json",
      text: JSON.stringify(
        {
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
          env: {
            ANTHROPIC_BASE_URL: root,
            ANTHROPIC_MODEL: model,
            CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "1",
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
      "[features]",
      "api_key_model_discovery = true",
      "",
      "[model_providers.litellm]",
      `name = "${productNames.liteLLM}"`,
      `base_url = ${JSON.stringify(root + "/v1")}`,
      `model_catalog_url = ${JSON.stringify(root + "/v1/models")}`,
      'env_key = "LITELLM_API_KEY"',
      'wire_api = "responses"',
    ].join("\n"),
  };
}
