import type { LanguageModelChatInformation } from "vscode";

export interface GatewayModel {
  readonly id: string;
  readonly mode: string | undefined;
  readonly maxInputTokens: number | undefined;
  readonly maxOutputTokens: number | undefined;
  readonly inputCostPerMtok: number | undefined;
  readonly outputCostPerMtok: number | undefined;
  readonly supportedReasoningEfforts: readonly string[];
  readonly capabilities: readonly string[];
}

export interface ParsedModelList {
  readonly models: readonly GatewayModel[];
  readonly dropped: number;
}

export interface ReasoningEffortSchema {
  readonly properties: {
    readonly reasoningEffort: {
      readonly type: "string";
      readonly title: string;
      readonly enum: readonly string[];
      readonly enumItemLabels: readonly string[];
      readonly default: string;
      readonly group: "navigation";
    };
  };
}

export type ModelInformation = LanguageModelChatInformation & { readonly configurationSchema?: ReasoningEffortSchema };

export const REASONING_EFFORT_KEY = "reasoningEffort";
export const GATEWAY_DEFAULT_EFFORT = "default";
export const VISION_CAPABILITY = "vision";
export const TOOL_CALLING_CAPABILITY = "function_calling";
const SUPPORTS_PREFIX = "supports_";
export const ASSUMED_MAX_INPUT_TOKENS = 128000;
export const ASSUMED_MAX_OUTPUT_TOKENS = 4096;

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

const finiteNumber = (value: unknown): number | undefined => (typeof value === "number" && Number.isFinite(value) ? value : undefined);

const stringList = (value: unknown): readonly string[] => (Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : []);

const capabilityNames = (value: unknown): readonly string[] => {
  const names = Array.isArray(value)
    ? stringList(value)
    : isRecord(value)
      ? Object.entries(value).filter((entry) => entry[1] === true).map((entry) => entry[0])
      : [];
  return names.map((name) => (name.startsWith(SUPPORTS_PREFIX) ? name.slice(SUPPORTS_PREFIX.length) : name));
};

const parseModel = (entry: unknown): GatewayModel | undefined => {
  if (!isRecord(entry) || typeof entry.id !== "string" || entry.id === "") {
    return undefined;
  }
  const info = isRecord(entry.x_litellm) ? entry.x_litellm : {};
  return {
    id: entry.id,
    mode: typeof info.mode === "string" ? info.mode : undefined,
    maxInputTokens: finiteNumber(info.max_input_tokens),
    maxOutputTokens: finiteNumber(info.max_output_tokens),
    inputCostPerMtok: finiteNumber(info.input_cost_per_mtok),
    outputCostPerMtok: finiteNumber(info.output_cost_per_mtok),
    supportedReasoningEfforts: stringList(info.supported_reasoning_efforts),
    capabilities: capabilityNames(info.capabilities),
  };
};

export const parseModelList = (body: unknown): ParsedModelList => {
  if (!isRecord(body) || !Array.isArray(body.data)) {
    return { models: [], dropped: 0 };
  }
  const parsed = body.data.map(parseModel);
  const models = parsed.filter((model): model is GatewayModel => model !== undefined);
  return { models, dropped: parsed.length - models.length };
};

export const isChatModel = (model: GatewayModel): boolean => model.mode === undefined || model.mode === "chat";

export const formatUsdPerMtok = (price: number): string => `$${price === 0 || price >= 0.01 ? price.toFixed(2) : price.toPrecision(2)}`;

const priceOrUnknown = (price: number | undefined): string => (price === undefined ? "n/a" : formatUsdPerMtok(price));

const capitalize = (value: string): string => value.charAt(0).toUpperCase() + value.slice(1);

const effortSchema = (efforts: readonly string[]): ReasoningEffortSchema => ({
  properties: {
    reasoningEffort: {
      type: "string",
      title: "Reasoning Effort",
      enum: [GATEWAY_DEFAULT_EFFORT, ...efforts],
      enumItemLabels: ["Gateway default", ...efforts.map(capitalize)],
      default: GATEWAY_DEFAULT_EFFORT,
      group: "navigation",
    },
  },
});

const tooltipFor = (model: GatewayModel, maxInput: number, maxOutput: number): string =>
  [
    `LiteLLM model ${model.id}`,
    `Input: ${priceOrUnknown(model.inputCostPerMtok)} per 1M tokens`,
    `Output: ${priceOrUnknown(model.outputCostPerMtok)} per 1M tokens`,
    `Context: ${maxInput} in / ${maxOutput} out tokens`,
    ...(model.supportedReasoningEfforts.length === 0 ? [] : [`Reasoning effort: ${model.supportedReasoningEfforts.join(", ")}`]),
  ].join("  \n");

export const toModelInformation = (model: GatewayModel): ModelInformation => {
  const maxInput = model.maxInputTokens ?? ASSUMED_MAX_INPUT_TOKENS;
  const maxOutput = model.maxOutputTokens ?? ASSUMED_MAX_OUTPUT_TOKENS;
  return {
    id: model.id,
    name: model.id,
    family: model.id,
    version: "1.0",
    detail: `${priceOrUnknown(model.inputCostPerMtok)} in / ${priceOrUnknown(model.outputCostPerMtok)} out per 1M tokens`,
    tooltip: tooltipFor(model, maxInput, maxOutput),
    maxInputTokens: maxInput,
    maxOutputTokens: maxOutput,
    capabilities: {
      imageInput: model.capabilities.includes(VISION_CAPABILITY),
      toolCalling: model.capabilities.includes(TOOL_CALLING_CAPABILITY),
    },
    ...(model.supportedReasoningEfforts.length === 0 ? {} : { configurationSchema: effortSchema(model.supportedReasoningEfforts) }),
  };
};

export const estimateTokens = (text: string): number => Math.ceil(text.length / 4);
