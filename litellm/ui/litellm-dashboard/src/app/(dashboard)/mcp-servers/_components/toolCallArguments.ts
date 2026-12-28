import type { TFunction } from "i18next";
import type { Resolver, ResolverResult } from "react-hook-form";

import i18n from "@/i18n/i18n";
import { InputSchema, InputSchemaProperty } from "@/components/mcp_tools/types";

export interface ToolArgumentField {
  readonly key: string;
  readonly prop: InputSchemaProperty;
  readonly required: boolean;
}

export interface ToolArgumentsFormValues {
  args: unknown[];
}

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

export const resolveSchemaProperty = (prop: InputSchemaProperty): InputSchemaProperty => {
  if (prop.type !== undefined) return prop;
  const members = (prop.anyOf ?? prop.oneOf ?? []).filter((member) => member.type !== "null");
  if (members.length !== 1 || members[0].type === undefined) return prop;
  return {
    ...members[0],
    description: prop.description ?? members[0].description,
    default: prop.default !== undefined ? prop.default : members[0].default,
  };
};

const isJsonField = (prop: InputSchemaProperty): boolean => prop.type === "object" || prop.type === "array";

export const toolArgumentFields = (schema: InputSchema): readonly ToolArgumentField[] =>
  Object.entries(schema.properties ?? {}).map(([key, prop]) => ({
    key,
    prop,
    required: schema.required?.includes(key) ?? false,
  }));

type ParsedJson = { readonly kind: "ok"; readonly value: unknown } | { readonly kind: "invalid" };

const parseJson = (raw: unknown): ParsedJson => {
  if (typeof raw !== "string") return { kind: "ok", value: raw };
  try {
    return { kind: "ok", value: JSON.parse(raw) };
  } catch {
    return { kind: "invalid" };
  }
};

const isBlank = (value: unknown): boolean => value === undefined || value === null || value === "";

const isUnsetArgument = (prop: InputSchemaProperty, value: unknown): boolean =>
  prop.type === "string" && prop.enum ? value == null : isBlank(typeof value === "string" ? value.trim() : value);

export const validateToolArgument = (
  field: ToolArgumentField,
  value: unknown,
  t: TFunction = i18n.t.bind(i18n),
): string | undefined => {
  const prop = resolveSchemaProperty(field.prop);
  if (field.required && isUnsetArgument(prop, value)) {
    return t("mcpServers.toolCallArguments.validation.required", { field: field.key });
  }
  if (prop.type === "string" && prop.enum) {
    if (!isUnsetArgument(prop, value) && !prop.enum.includes(String(value)))
      return t("mcpServers.toolCallArguments.validation.invalidOption", { field: field.key });
  }
  if (!isJsonField(prop) || (isBlank(value) && !field.required)) {
    return undefined;
  }
  const parsed = parseJson(value);
  if (parsed.kind === "invalid") {
    return t("mcpServers.toolCallArguments.validation.invalidJson");
  }
  if (prop.type === "object" && !isPlainObject(parsed.value)) {
    return t("mcpServers.toolCallArguments.validation.expectedObject");
  }
  if (prop.type === "array" && !Array.isArray(parsed.value)) {
    return t("mcpServers.toolCallArguments.validation.expectedArray");
  }
  return undefined;
};

const coerceArgument = (declared: InputSchemaProperty, value: unknown): unknown => {
  const prop = resolveSchemaProperty(declared);
  const normalized = typeof value === "string" && !prop.enum ? value.trim() : value;
  switch (prop.type) {
    case "boolean":
      return normalized === "true" || normalized === true;
    case "number":
    case "integer": {
      const numeric = Number(normalized);
      if (Number.isNaN(numeric)) return normalized;
      return prop.type === "integer" ? Math.trunc(numeric) : numeric;
    }
    case "object":
    case "array": {
      const parsed = parseJson(normalized);
      if (parsed.kind === "invalid") return normalized;
      if (prop.type === "object" && isPlainObject(parsed.value)) return parsed.value;
      if (prop.type === "array" && Array.isArray(parsed.value)) return parsed.value;
      return normalized;
    }
    case "string":
      return String(normalized);
    default:
      return normalized;
  }
};

export const buildToolCallArguments = (
  fields: readonly ToolArgumentField[],
  values: readonly unknown[],
): Record<string, unknown> =>
  Object.fromEntries(
    fields
      .map((field, index) => ({ field, value: values[index] }))
      .filter(({ field, value }) => !isUnsetArgument(resolveSchemaProperty(field.prop), value))
      .map(({ field, value }) => [field.key, coerceArgument(field.prop, value)]),
  );

export const toolArgumentsResolver =
  (fields: readonly ToolArgumentField[], t: TFunction = i18n.t.bind(i18n)): Resolver<ToolArgumentsFormValues> =>
  (values): ResolverResult<ToolArgumentsFormValues> => {
    const issues = fields
      .map((field, index) => ({ index, message: validateToolArgument(field, values.args[index], t) }))
      .filter((issue): issue is { index: number; message: string } => issue.message !== undefined);

    if (issues.length === 0) {
      return { values, errors: {} };
    }

    return {
      values: {},
      errors: {
        args: Object.fromEntries(issues.map(({ index, message }) => [index, { type: "validate", message }])),
      },
    };
  };

export const hasNestedParamsSchema = (schema: InputSchema): boolean => {
  const params = schema.properties?.params;
  if (params === undefined) return false;
  return params.type === "object" && params.properties !== undefined;
};

interface SeedTracker {
  missesRequiredValue: boolean;
}

function buildArrayItems(
  items: InputSchemaProperty | InputSchemaProperty[] | undefined,
  tracker?: SeedTracker,
): unknown[] {
  if (!items) return [];
  if (Array.isArray(items)) {
    const itemTracker: SeedTracker = { missesRequiredValue: false };
    const seeded = items.map((item) => buildDefaultValue(item, undefined, itemTracker));
    if (seeded.includes(undefined)) return [];
    if (tracker && itemTracker.missesRequiredValue) tracker.missesRequiredValue = true;
    return seeded;
  }
  const itemDefault = buildDefaultValue(items, undefined, tracker);
  return itemDefault === undefined ? [] : [itemDefault];
}

function buildObjectDefault(
  prop: InputSchemaProperty,
  effectiveDefault: unknown,
  tracker?: SeedTracker,
): Record<string, unknown> {
  const base: Record<string, unknown> = isPlainObject(effectiveDefault) ? effectiveDefault : {};
  if (!prop.properties) return { ...base };
  return {
    ...base,
    ...Object.fromEntries(
      Object.entries(prop.properties)
        .map(([childKey, childProp]) => [childKey, buildDefaultValue(childProp, base[childKey], tracker)] as const)
        .filter(([childKey, value]) => {
          if (value === undefined && tracker && prop.required?.includes(childKey)) tracker.missesRequiredValue = true;
          return value !== undefined;
        }),
    ),
  };
}

function buildArrayDefault(prop: InputSchemaProperty, effectiveDefault: unknown, tracker?: SeedTracker): unknown {
  if (Array.isArray(effectiveDefault)) {
    const itemSchema = prop.items;
    if (!itemSchema) return effectiveDefault;
    if (effectiveDefault.length === 0) {
      const sample = buildArrayItems(itemSchema, tracker);
      return sample.length > 0 ? sample : effectiveDefault;
    }
    if (Array.isArray(itemSchema)) {
      return effectiveDefault.map((value: unknown, index: number) =>
        buildDefaultValue(itemSchema[index] ?? itemSchema[itemSchema.length - 1], value, tracker),
      );
    }
    return effectiveDefault.map((value: unknown) => buildDefaultValue(itemSchema, value, tracker));
  }
  if (effectiveDefault !== undefined) return effectiveDefault;
  return buildArrayItems(prop.items, tracker);
}

function buildDefaultValue(
  declared: InputSchemaProperty | undefined,
  overrideDefault?: unknown,
  tracker?: SeedTracker,
): unknown {
  if (!declared) return undefined;
  const prop = resolveSchemaProperty(declared);
  const effectiveDefault: unknown = overrideDefault !== undefined ? overrideDefault : prop.default;
  if (effectiveDefault === null) return null;

  if (prop.type === "object") return buildObjectDefault(prop, effectiveDefault, tracker);
  if (prop.type === "array") {
    const seeded = buildArrayDefault(prop, effectiveDefault, tracker);
    if (tracker && Array.isArray(seeded) && seeded.length < (prop.minItems ?? 0)) tracker.missesRequiredValue = true;
    return seeded;
  }
  if (effectiveDefault !== undefined) return effectiveDefault;

  return prop.type === "integer" || prop.type === "number" || prop.type === "boolean" ? undefined : "";
}

export const initialArgumentValues = (fields: readonly ToolArgumentField[]): unknown[] =>
  fields.map(({ prop, required }) => {
    const resolved = resolveSchemaProperty(prop);
    if (resolved.type === "string" && resolved.enum && resolved.default === undefined) return null;
    if (resolved.default === undefined) {
      if (resolved.type === "boolean") return null;
      if (resolved.type === "integer" || resolved.type === "number") return "";
    }
    const tracker: SeedTracker = { missesRequiredValue: false };
    const defaultValue = buildDefaultValue(resolved, undefined, tracker);
    if (isJsonField(resolved)) {
      if (!required && tracker.missesRequiredValue) return "";
      return isBlank(defaultValue) ? "" : JSON.stringify(defaultValue, null, 2);
    }
    return defaultValue;
  });

export const argumentsFormKey = (schema: InputSchema): string => JSON.stringify(schema);
