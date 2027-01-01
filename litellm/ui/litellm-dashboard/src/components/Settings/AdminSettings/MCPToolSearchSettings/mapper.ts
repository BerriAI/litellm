import type {
  MCPToolSearchSettings,
  MCPToolSearchSettingsResponse,
} from "@/app/(dashboard)/hooks/mcpToolSearchSettings/useMCPToolSearchSettings";

import type { ToolSearchFormValues } from "./schema";

export const TOP_K_MIN = 1;
export const TOP_K_MAX = 100;

export const DEFAULT_FORM_VALUES: ToolSearchFormValues = {
  embedding_model: null,
  rerank_model: null,
  top_k: 5,
  similarity_threshold: 0,
  core_tools_text: "",
};

type StoredToolSearchValues = MCPToolSearchSettingsResponse["values"];

export const parseCoreTools = (text: string): string[] =>
  Array.from(
    new Set(
      text
        .split(/[\n,]/)
        .map((name) => name.trim())
        .filter((name) => name.length > 0),
    ),
  );

export const clampTopK = (value: number): number => Math.min(TOP_K_MAX, Math.max(TOP_K_MIN, Math.round(value)));

export const storedValuesToForm = (values: StoredToolSearchValues): ToolSearchFormValues => ({
  embedding_model:
    typeof values.embedding_model === "string" ? values.embedding_model : DEFAULT_FORM_VALUES.embedding_model,
  rerank_model: typeof values.rerank_model === "string" ? values.rerank_model : DEFAULT_FORM_VALUES.rerank_model,
  top_k: typeof values.top_k === "number" && Number.isFinite(values.top_k) ? values.top_k : DEFAULT_FORM_VALUES.top_k,
  similarity_threshold:
    typeof values.similarity_threshold === "number" && Number.isFinite(values.similarity_threshold)
      ? values.similarity_threshold
      : DEFAULT_FORM_VALUES.similarity_threshold,
  core_tools_text: Array.isArray(values.core_tools)
    ? values.core_tools.filter((item): item is string => typeof item === "string").join("\n")
    : "",
});

export const formToPayload = (form: ToolSearchFormValues): MCPToolSearchSettings => ({
  embedding_model: form.embedding_model?.trim() || null,
  rerank_model: form.rerank_model,
  top_k: clampTopK(form.top_k),
  similarity_threshold: form.similarity_threshold,
  core_tools: parseCoreTools(form.core_tools_text),
});
