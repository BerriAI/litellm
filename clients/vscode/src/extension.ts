import * as vscode from "vscode";
import { GatewayHttpError, streamChat, toWireMessages, type ChatPart, type SourceMessage } from "./chat.ts";
import { API_KEY_SECRET, applicationSetting, BASE_URL_SETTING, encodeStoredKey, endpoint, loadGatewayConfig, parseBaseUrl, type GatewayConfig, type SettingsReader } from "./config.ts";
import { estimateTokens, GATEWAY_DEFAULT_EFFORT, isChatModel, parseModelList, REASONING_EFFORT_KEY, toModelInformation, type ModelInformation } from "./models.ts";

export const VENDOR = "litellm";
export const REFRESH_COMMAND = "litellm.refreshModels";
export const SET_API_KEY_COMMAND = "litellm.setApiKey";
export const TRUNCATED_MESSAGE = "The model stopped at its output token limit before finishing the response";

type ModelConfiguration = { readonly [key: string]: unknown };

declare module "vscode" {
  interface ProvideLanguageModelChatResponseOptions {
    readonly modelConfiguration?: ModelConfiguration;
  }
}

const withAbortSignal = async <T>(token: vscode.CancellationToken, run: (signal: AbortSignal) => Promise<T>): Promise<T> => {
  const controller = new AbortController();
  const subscription = token.onCancellationRequested(() => controller.abort());
  try {
    return await run(controller.signal);
  } finally {
    subscription.dispose();
  }
};

const reasoningEffortFrom = (configuration: ModelConfiguration | undefined): string | undefined => {
  const effort = configuration?.[REASONING_EFFORT_KEY];
  return typeof effort === "string" && effort !== GATEWAY_DEFAULT_EFFORT ? effort : undefined;
};

const toVscodePart = (part: ChatPart): vscode.LanguageModelResponsePart => {
  switch (part.kind) {
    case "text":
      return new vscode.LanguageModelTextPart(part.value);
    case "tool_call":
      return new vscode.LanguageModelToolCallPart(part.callId, part.name, part.input);
    case "invalid_tool_call":
      throw new Error(`The model returned invalid JSON arguments for tool ${part.name}`);
    case "truncated":
      throw new Error(TRUNCATED_MESSAGE);
  }
};

const applicationSettings = (): SettingsReader => {
  const configuration = vscode.workspace.getConfiguration(VENDOR);
  return { get: (key) => applicationSetting(configuration.inspect(key)) };
};

const messageText = (message: string | vscode.LanguageModelChatRequestMessage): string =>
  typeof message === "string"
    ? message
    : message.content.map((part) => (part instanceof vscode.LanguageModelTextPart ? part.value : "")).join("");

export class LiteLLMChatProvider implements vscode.LanguageModelChatProvider<ModelInformation>, vscode.Disposable {
  private readonly changeEmitter = new vscode.EventEmitter<void>();
  readonly onDidChangeLanguageModelChatInformation = this.changeEmitter.event;
  private readonly context: vscode.ExtensionContext;

  constructor(context: vscode.ExtensionContext) {
    this.context = context;
  }

  refresh(): void {
    this.changeEmitter.fire();
  }

  dispose(): void {
    this.changeEmitter.dispose();
  }

  private config(): Promise<GatewayConfig> {
    return loadGatewayConfig(applicationSettings(), this.context.secrets);
  }

  async provideLanguageModelChatInformation(options: { readonly silent: boolean }, token: vscode.CancellationToken): Promise<ModelInformation[]> {
    const config = await this.config().catch((error: unknown) => {
      if (options.silent) {
        return undefined;
      }
      throw error;
    });
    if (config === undefined) {
      return [];
    }
    const body = await withAbortSignal(token, async (signal) => {
      const response = await fetch(endpoint(config, "v1/models"), { headers: { authorization: `Bearer ${config.apiKey}` }, signal });
      if (!response.ok) {
        throw new GatewayHttpError(response.status, `The gateway answered ${response.status} for /v1/models`);
      }
      return (await response.json()) as unknown;
    });
    const { models, dropped } = parseModelList(body);
    if (dropped > 0) {
      void vscode.window.showWarningMessage(`LiteLLM skipped ${dropped} model entries without an id`);
    }
    return models.filter(isChatModel).map(toModelInformation);
  }

  async provideLanguageModelChatResponse(
    model: ModelInformation,
    messages: readonly vscode.LanguageModelChatRequestMessage[],
    options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken,
  ): Promise<void> {
    const config = await this.config();
    const effort = reasoningEffortFrom(options.modelConfiguration);
    const tools = (options.tools ?? []).map((tool) => ({
      type: "function",
      function: { name: tool.name, description: tool.description, parameters: tool.inputSchema ?? { type: "object", properties: {} } },
    }));
    try {
      await withAbortSignal(token, async (signal) => {
        const parts = streamChat({
          config,
          model: model.id,
          messages: toWireMessages(messages as readonly SourceMessage[]),
          tools,
          toolChoice: options.toolMode === vscode.LanguageModelChatToolMode.Required ? "required" : "auto",
          ...(effort === undefined ? {} : { reasoningEffort: effort }),
          signal,
        });
        for await (const part of parts) {
          progress.report(toVscodePart(part));
        }
      });
    } catch (error) {
      if (token.isCancellationRequested) {
        return;
      }
      throw error;
    }
  }

  async provideTokenCount(_model: ModelInformation, text: string | vscode.LanguageModelChatRequestMessage): Promise<number> {
    return estimateTokens(messageText(text));
  }
}

const promptForApiKey = async (context: vscode.ExtensionContext, provider: LiteLLMChatProvider): Promise<void> => {
  const key = await vscode.window.showInputBox({ title: "LiteLLM API key", password: true, ignoreFocusOut: true });
  if (key === undefined || key.trim() === "") {
    return;
  }
  const origin = parseBaseUrl(applicationSettings().get(BASE_URL_SETTING)).origin;
  await context.secrets.store(API_KEY_SECRET, encodeStoredKey(origin, key.trim()));
  provider.refresh();
};

export function activate(context: vscode.ExtensionContext): void {
  const provider = new LiteLLMChatProvider(context);
  context.subscriptions.push(
    provider,
    vscode.lm.registerLanguageModelChatProvider(VENDOR, provider),
    vscode.commands.registerCommand(REFRESH_COMMAND, () => provider.refresh()),
    vscode.commands.registerCommand(SET_API_KEY_COMMAND, () => promptForApiKey(context, provider)),
  );
}

export function deactivate(): void {}
