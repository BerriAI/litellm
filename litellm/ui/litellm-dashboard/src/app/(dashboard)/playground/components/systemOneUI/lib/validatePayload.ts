import type { TFunction } from "i18next";
import { z } from "zod";
import i18n from "@/i18n/i18n";
import type { DecisionModelInfo } from "../../../llm_calls/system_one";
import { issueLabel } from "./issueLabel";
import { resolveImageLimits, validateAudioClips, validateImages, validateVideoClips } from "./mediaValidation";
import { openAIDecisionsRequestSchema, type OpenAIDecisionsRequest } from "./openAIDecisions";
import {
  decisionsRequestSchema,
  systemOneRequestSchema,
  type DecisionEndpoint,
  type PlaygroundRequest,
} from "./schemas";

const RECOMMENDED_MAX_SCORE_LEVELS = 10;

export interface SystemOnePayloadIssue {
  path: string;
  label: string;
  message: string;
  severity: "error" | "warning";
}

export interface PayloadValidation<T> {
  isValid: boolean;
  payload?: T;
  issues: SystemOnePayloadIssue[];
}

export type SystemOnePayloadValidation = PayloadValidation<PlaygroundRequest>;

export const errorCount = (validation: PayloadValidation<unknown>): number =>
  validation.issues.filter((issue) => issue.severity === "error").length;

const error = (path: readonly PropertyKey[], message: string, t: TFunction): SystemOnePayloadIssue => ({
  path: path.length > 0 ? path.join(".") : "root",
  label: issueLabel(path, t),
  message,
  severity: "error",
});

const toIssue = (path: PropertyKey[], message: string, t: TFunction): SystemOnePayloadIssue =>
  path[0] === "questions" && path[1] === ""
    ? error(["questions"], t("playground.systemOne.validatePayload.nameEveryQuestion"), t)
    : error(path, message, t);

const invalid = (path: string, message: string, t: TFunction) => ({
  isValid: false,
  issues: [error([path], message, t)],
});

export function parseJson(raw: string): { ok: true; value: unknown } | { ok: false; message: string } {
  try {
    return { ok: true, value: JSON.parse(raw) };
  } catch (cause: unknown) {
    return { ok: false, message: cause instanceof Error ? cause.message : String(cause) };
  }
}

const scoreLevelWarnings = (payload: PlaygroundRequest, t: TFunction): SystemOnePayloadIssue[] =>
  Object.entries(payload.questions)
    .filter(([, question]) => question.type === "score" && question.criteria.length > RECOMMENDED_MAX_SCORE_LEVELS)
    .map(([id]) => ({
      path: `questions.${id}.criteria`,
      label: issueLabel(["questions", id, "criteria"], t),
      message: t("playground.systemOne.validatePayload.tooManyLevels", { max: RECOMMENDED_MAX_SCORE_LEVELS }),
      severity: "warning",
    }));

function validatePayload<T>(raw: string, schema: z.ZodType<T>, t: TFunction): PayloadValidation<T> {
  if (!raw.trim()) {
    return invalid("root", t("playground.systemOne.validatePayload.empty"), t);
  }

  const json = parseJson(raw);
  if (!json.ok) {
    return invalid("syntax", t("playground.systemOne.validatePayload.invalidJson", { message: json.message }), t);
  }

  const result = schema.safeParse(json.value);
  if (!result.success) {
    return {
      isValid: false,
      issues: result.error.issues.map((issue) => toIssue(issue.path, issue.message, t)),
    };
  }

  return { isValid: true, payload: result.data, issues: [] };
}

const isBlankContext = (context: unknown): boolean =>
  (typeof context === "string" && context.trim() === "") || (Array.isArray(context) && context.length === 0);

const hasMediaAttachments = (record: Record<string, unknown>): boolean =>
  (["images", "audio", "videos"] as const).some((field) => Array.isArray(record[field]) && record[field].length > 0);

const isMissingContext = (raw: string, path: "state" | "input"): boolean => {
  const json = parseJson(raw);
  if (!json.ok || typeof json.value !== "object" || json.value === null) {
    return false;
  }
  const record = json.value as Record<string, unknown>;
  if (path === "state" && hasMediaAttachments(record)) {
    return false;
  }
  return isBlankContext(record[path]);
};

const requireContext = <T>(
  raw: string,
  path: "state" | "input",
  result: PayloadValidation<T>,
  t: TFunction,
): PayloadValidation<T> =>
  isMissingContext(raw, path)
    ? {
        ...result,
        isValid: false,
        issues: [error([path], t("playground.systemOne.validatePayload.missingContext"), t)],
      }
    : result;

function extractOpenAIImages(input: OpenAIDecisionsRequest["input"]): string[] {
  if (typeof input === "string") {
    return [];
  }
  const urls: string[] = [];
  for (const message of input) {
    if (Array.isArray(message.content)) {
      for (const part of message.content) {
        if (part.type === "input_image") {
          urls.push(part.image_url);
        }
      }
    }
  }
  return urls;
}

function mergeIssues<T>(
  result: PayloadValidation<T>,
  extraIssues: readonly SystemOnePayloadIssue[],
): PayloadValidation<T> {
  if (extraIssues.length === 0) {
    return result;
  }
  const issues = [...result.issues, ...extraIssues];
  return {
    ...result,
    isValid: result.isValid && extraIssues.every((issue) => issue.severity !== "error"),
    issues,
  };
}

export function validateSystemOnePayload(
  raw: string,
  endpoint?: DecisionEndpoint,
  t: TFunction = i18n.t.bind(i18n),
  modelInfo?: DecisionModelInfo,
): SystemOnePayloadValidation {
  const schema = endpoint === "/v1/systemone" ? decisionsRequestSchema : systemOneRequestSchema;
  const result = validatePayload<PlaygroundRequest>(raw, schema, t);
  const withWarnings = result.payload ? { ...result, issues: scoreLevelWarnings(result.payload, t) } : result;
  const withContext = requireContext(raw, "state", withWarnings, t);
  if (!withContext.payload) {
    return withContext;
  }
  const limits = resolveImageLimits(modelInfo?.providers);
  const mediaIssues = [
    ...validateImages(withContext.payload.images ?? [], limits, ["images"], t),
    ...validateAudioClips(withContext.payload.audio ?? [], modelInfo?.supports_audio_input, t),
    ...validateVideoClips(withContext.payload.videos ?? [], modelInfo?.supports_video_input, t),
  ];
  return mergeIssues(withContext, mediaIssues);
}

export function validateOpenAIDecisionsPayload(
  raw: string,
  t: TFunction = i18n.t.bind(i18n),
  modelInfo?: DecisionModelInfo,
): PayloadValidation<OpenAIDecisionsRequest> {
  const result = validatePayload<OpenAIDecisionsRequest>(raw, openAIDecisionsRequestSchema, t);
  const withContext = requireContext(raw, "input", result, t);
  if (!withContext.payload) {
    return withContext;
  }
  const limits = resolveImageLimits(modelInfo?.providers);
  const imageIssues = validateImages(extractOpenAIImages(withContext.payload.input), limits, ["images"], t);
  return mergeIssues(withContext, imageIssues);
}
