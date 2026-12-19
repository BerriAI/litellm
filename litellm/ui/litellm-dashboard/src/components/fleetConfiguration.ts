import type { FleetKeyUpdate } from "@/lib/http/controlPlane";
import type { components } from "@/lib/http/controlPlaneSchema";

type Schema = components["schemas"];
export type ConfigError = "invalidParameters" | "invalidLimit" | "keyNeedsLimits" | "selectTargets" | "invalidModelId";
export type ConfigResult<T> = { ok: true; value: T } | { ok: false; error: ConfigError };
type FleetDraft =
  | { kind: "model"; mode: "adopt" }
  | { kind: "model"; mode: "define" }
  | { kind: "model"; mode: "edit"; detail: Schema["FleetModelDetail"] }
  | { kind: "key"; mode: "adopt" }
  | { kind: "key"; mode: "edit"; detail: Schema["FleetKeyDetail"] };

export type { FleetDraft };

export function field(form: FormData, name: string): string {
  const value = form.get(name);
  return typeof value === "string" ? value : "";
}

export function targetSelection(form: FormData): ConfigResult<string[]> {
  const targets = form.getAll("dataplanes").filter((target): target is string => typeof target === "string");
  return targets.length ? { ok: true, value: targets } : { ok: false, error: "selectTargets" };
}

export function modelIdentifier(form: FormData): ConfigResult<string> {
  const id = field(form, "id").trim();
  return /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(id)
    ? { ok: true, value: id }
    : { ok: false, error: "invalidModelId" };
}

function limit(form: FormData, name: string, fraction = false): ConfigResult<number | null | undefined> {
  const raw = field(form, name).trim();
  if (!raw) return { ok: true, value: undefined };
  if (raw === "null") return { ok: true, value: null };
  const value = Number(raw);
  if (!(fraction ? /^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i : /^\d+$/).test(raw) || !Number.isFinite(value)) {
    return { ok: false, error: "invalidLimit" };
  }
  if (!fraction && !Number.isSafeInteger(value)) return { ok: false, error: "invalidLimit" };
  return { ok: true, value };
}

function parameters(raw: string): ConfigResult<Schema["FleetModelPut"]["litellm_params"]> {
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return { ok: false, error: "invalidParameters" };
  }
  if (typeof value !== "object" || value === null || !("model" in value)) {
    return { ok: false, error: "invalidParameters" };
  }
  if (typeof value.model !== "string" || !value.model.trim()) {
    return { ok: false, error: "invalidParameters" };
  }
  return { ok: true, value: { ...value } };
}

export function modelConfiguration(form: FormData): ConfigResult<Schema["FleetModelPut"]> {
  const params = parameters(field(form, "parameters"));
  if (!params.ok) return params;
  const tpm = limit(form, "tpm");
  if (!tpm.ok) return tpm;
  const rpm = limit(form, "rpm");
  if (!rpm.ok) return rpm;
  const targets = targetSelection(form);
  if (!targets.ok) return targets;
  return {
    ok: true,
    value: {
      model_name: field(form, "name"),
      litellm_params: params.value,
      tpm: tpm.value,
      rpm: rpm.value,
      dataplanes: targets.value,
    },
  };
}

export function keyConfiguration(form: FormData): ConfigResult<FleetKeyUpdate> {
  const rawModels = field(form, "models").trim();
  const models =
    rawModels && rawModels !== "[]"
      ? rawModels
          .split("\n")
          .map((name) => name.trim())
          .filter(Boolean)
      : [];
  const tpm_limit = limit(form, "tpm");
  if (!tpm_limit.ok) return tpm_limit;
  const rpm_limit = limit(form, "rpm");
  if (!rpm_limit.ok) return rpm_limit;
  const max_budget = limit(form, "budget", true);
  if (!max_budget.ok) return max_budget;
  const allowedModels = rawModels ? models : undefined;
  if ([allowedModels, tpm_limit.value, rpm_limit.value, max_budget.value].every((value) => value === undefined)) {
    return { ok: false, error: "keyNeedsLimits" };
  }
  const targets = targetSelection(form);
  if (!targets.ok) return targets;
  return {
    ok: true,
    value: {
      models: allowedModels,
      tpm_limit: tpm_limit.value,
      rpm_limit: rpm_limit.value,
      max_budget: max_budget.value,
      dataplanes: targets.value,
    },
  };
}
