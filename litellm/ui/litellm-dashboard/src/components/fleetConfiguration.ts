import type { FleetKeyUpdate } from "@/lib/http/controlPlane";
import type { components } from "@/lib/http/controlPlaneSchema";

type Schema = components["schemas"];
type ConfigError = "invalidParameters" | "invalidLimit" | "keyNeedsLimits" | "selectTargets" | "invalidModelId";
type FleetDraft =
  | { kind: "model"; mode: "adopt" }
  | { kind: "model"; mode: "define" }
  | { kind: "model"; mode: "edit"; detail: Schema["FleetModelDetail"] }
  | { kind: "key"; mode: "adopt" }
  | { kind: "key"; mode: "edit"; detail: Schema["FleetKeyDetail"] };

export type { FleetDraft };

export class FleetConfigurationError extends Error {
  constructor(readonly code: ConfigError) {
    super(code);
  }
}

export function field(form: FormData, name: string): string {
  const value = form.get(name);
  return typeof value === "string" ? value : "";
}

export function targetSelection(form: FormData): string[] {
  const targets = form.getAll("dataplanes").filter((target): target is string => typeof target === "string");
  if (targets.length === 0) throw new FleetConfigurationError("selectTargets");
  return targets;
}

export function modelIdentifier(form: FormData): string {
  const id = field(form, "id").trim();
  if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(id)) throw new FleetConfigurationError("invalidModelId");
  return id;
}

function limit(form: FormData, name: string, fraction = false): number | null | undefined {
  const raw = field(form, name).trim();
  if (!raw) return undefined;
  if (raw === "null") return null;
  const value = Number(raw);
  if (!(fraction ? /^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i : /^\d+$/).test(raw) || !Number.isFinite(value)) {
    throw new FleetConfigurationError("invalidLimit");
  }
  if (!fraction && !Number.isSafeInteger(value)) throw new FleetConfigurationError("invalidLimit");
  return value;
}

function parameters(raw: string): Schema["FleetModelPut"]["litellm_params"] {
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    throw new FleetConfigurationError("invalidParameters");
  }
  if (typeof value !== "object" || value === null || !("model" in value)) {
    throw new FleetConfigurationError("invalidParameters");
  }
  if (typeof value.model !== "string" || !value.model.trim()) {
    throw new FleetConfigurationError("invalidParameters");
  }
  return { ...value };
}

export function modelConfiguration(form: FormData): Schema["FleetModelPut"] {
  return {
    model_name: field(form, "name"),
    litellm_params: parameters(field(form, "parameters")),
    tpm: limit(form, "tpm"),
    rpm: limit(form, "rpm"),
    dataplanes: targetSelection(form),
  };
}

export function keyConfiguration(form: FormData): FleetKeyUpdate {
  const rawModels = field(form, "models").trim();
  const models =
    rawModels && rawModels !== "[]"
      ? rawModels
          .split("\n")
          .map((name) => name.trim())
          .filter(Boolean)
      : [];
  const tpm_limit = limit(form, "tpm");
  const rpm_limit = limit(form, "rpm");
  const max_budget = limit(form, "budget", true);
  const allowedModels = rawModels ? models : undefined;
  if ([allowedModels, tpm_limit, rpm_limit, max_budget].every((value) => value === undefined)) {
    throw new FleetConfigurationError("keyNeedsLimits");
  }
  return { models: allowedModels, tpm_limit, rpm_limit, max_budget, dataplanes: targetSelection(form) };
}
