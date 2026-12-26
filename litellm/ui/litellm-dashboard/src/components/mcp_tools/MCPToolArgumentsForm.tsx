import type { ParseKeys, TFunction } from "i18next";
import React, { forwardRef, useImperativeHandle, useMemo } from "react";
import { useTranslation } from "react-i18next";
import i18n from "@/i18n/i18n";
import { CircleHelp } from "lucide-react";
import { useForm, type Resolver, type ResolverResult } from "react-hook-form";
import { FieldGroup } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { MCPTool, InputSchema, InputSchemaProperty } from "./types";

type ToolFormValues = { args: unknown[] };

const argumentValues = (schema: InputSchema, values: ToolFormValues): Record<string, unknown> =>
  Object.fromEntries(Object.keys(schema.properties ?? {}).map((key, index) => [key, values.args[index]]));

const STRING_SCHEMA_MESSAGES: Readonly<Record<string, ParseKeys>> = { input: "mcpToolArguments.stringSchemaRequired" };

const BOOLEAN_ITEMS: readonly { value: boolean; label: ParseKeys }[] = [
  { value: true, label: "mcpToolArguments.booleanTrue" },
  { value: false, label: "mcpToolArguments.booleanFalse" },
];

const isBlank = (value: unknown): boolean => value === undefined || value === null || value === "";

const isUnsetArgument = (prop: InputSchemaProperty | undefined, value: unknown): boolean =>
  prop?.type === "string" && prop.enum ? value == null : isBlank(value);

const jsonErrorFor = (prop: InputSchemaProperty, value: unknown, t: TFunction): string | null => {
  try {
    const parsed = typeof value === "string" ? JSON.parse(value) : value;
    const isValidObject =
      prop.type === "object" && parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
    const isValidArray = prop.type === "array" && Array.isArray(parsed);
    if (isValidObject || isValidArray) return null;
    return prop.type === "object" ? t("mcpToolArguments.enterJsonObject") : t("mcpToolArguments.enterJsonArray");
  } catch {
    return t("mcpToolArguments.invalidJson");
  }
};

type FieldError = { type: string; message: string };

const collectErrors = (
  actualSchema: InputSchema,
  requiredMessages: Readonly<Record<string, ParseKeys>>,
  values: Record<string, unknown>,
  t: TFunction,
): Record<string, FieldError> => {
  const entries = Object.entries(actualSchema.properties ?? {}).flatMap<[string, FieldError]>(([key, prop]) => {
    const value = values[key];
    const blank = isUnsetArgument(prop, value);
    if (actualSchema.required?.includes(key) && blank) {
      return [
        [
          key,
          {
            type: "required",
            message: Object.hasOwn(requiredMessages, key)
              ? t(requiredMessages[key])
              : t("mcpToolArguments.pleaseEnter", { key }),
          },
        ],
      ];
    }
    if (prop.type === "string" && prop.enum) {
      if (!blank && !prop.enum.includes(String(value))) {
        return [[key, { type: "validate", message: t("mcpToolArguments.selectValid", { key }) }]];
      }
    }
    if (prop.type !== "object" && prop.type !== "array") return [];
    if (blank) return [];
    const message = jsonErrorFor(prop, value, t);
    return message === null ? [] : [[key, { type: "validate", message }]];
  });
  return Object.fromEntries(entries);
};

const buildResolver =
  (
    actualSchema: InputSchema,
    requiredMessages: Readonly<Record<string, ParseKeys>> = {},
    t: TFunction = i18n.t.bind(i18n),
  ): Resolver<ToolFormValues> =>
  (values): ResolverResult<ToolFormValues> => {
    const errors = collectErrors(actualSchema, requiredMessages, argumentValues(actualSchema, values), t);
    if (Object.keys(errors).length === 0) return { values, errors: {} };
    return {
      values: {},
      errors: {
        args: Object.fromEntries(
          Object.keys(actualSchema.properties ?? {}).flatMap((key, index) =>
            Object.hasOwn(errors, key) ? [[index, errors[key]]] : [],
          ),
        ),
      },
    };
  };

const labelFor = (key: string, prop: InputSchemaProperty, required: boolean): React.ReactNode => (
  <span className="flex items-center">
    {key} {required && <span className="text-destructive">*</span>}
    {prop.description && (
      <Tooltip>
        <TooltipTrigger render={<CircleHelp className="ml-2 size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
        <TooltipContent>{prop.description}</TooltipContent>
      </Tooltip>
    )}
  </span>
);

const isPlainObject = (value: unknown): value is Record<string, any> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

interface SeedTracker {
  missesRequiredValue: boolean;
}

function buildArrayItems(items?: InputSchemaProperty | InputSchemaProperty[], tracker?: SeedTracker): any[] {
  if (!items) return [];
  if (Array.isArray(items)) {
    const itemTracker: SeedTracker = { missesRequiredValue: false };
    const seeded = items.map((item) => buildDefaultValue(item, undefined, itemTracker));
    if (seeded.includes(undefined)) return [];
    if (tracker && itemTracker.missesRequiredValue) tracker.missesRequiredValue = true;
    return seeded;
  }
  const itemDefault = buildDefaultValue(items, undefined, tracker);
  return itemDefault !== undefined ? [itemDefault] : [];
}

function buildArrayDefault(prop: InputSchemaProperty, effectiveDefault: unknown, tracker?: SeedTracker): unknown {
  if (Array.isArray(effectiveDefault)) {
    const itemSchema = prop.items;
    if (!itemSchema) return effectiveDefault;
    if (effectiveDefault.length === 0) {
      const sample = buildArrayItems(itemSchema, tracker);
      return sample.length ? sample : effectiveDefault;
    }
    if (Array.isArray(itemSchema)) {
      return effectiveDefault.map((value, index) => {
        const schema = itemSchema[index] ?? itemSchema[itemSchema.length - 1];
        return buildDefaultValue(schema, value, tracker);
      });
    }
    return effectiveDefault.map((value) => buildDefaultValue(itemSchema, value, tracker));
  }
  if (effectiveDefault !== undefined) return effectiveDefault;
  return buildArrayItems(prop.items, tracker);
}

function buildDefaultValue(prop?: InputSchemaProperty, overrideDefault?: any, tracker?: SeedTracker): any {
  if (!prop) return undefined;
  const effectiveDefault = overrideDefault !== undefined ? overrideDefault : prop.default;

  if (prop.type === "object") {
    const base = isPlainObject(effectiveDefault) ? { ...effectiveDefault } : {};
    if (prop.properties) {
      Object.entries(prop.properties).forEach(([childKey, childProp]) => {
        const childDefault = buildDefaultValue(childProp, base[childKey], tracker);
        if (childDefault !== undefined) base[childKey] = childDefault;
        else if (tracker && prop.required?.includes(childKey)) tracker.missesRequiredValue = true;
      });
    }
    return base;
  }

  if (prop.type === "array") {
    const seeded = buildArrayDefault(prop, effectiveDefault, tracker);
    if (tracker && Array.isArray(seeded) && seeded.length < (prop.minItems ?? 0)) tracker.missesRequiredValue = true;
    return seeded;
  }

  if (effectiveDefault !== undefined) return effectiveDefault;
  return prop.type === "integer" || prop.type === "number" || prop.type === "boolean" ? undefined : "";
}

const getInitialValueForField = (prop: InputSchemaProperty, required: boolean): any => {
  if (prop.type === "string" && prop.enum && prop.default === undefined) return null;
  if (prop.default === undefined) {
    if (prop.type === "boolean") return null;
    if (prop.type === "integer" || prop.type === "number") return "";
  }
  const tracker: SeedTracker = { missesRequiredValue: false };
  const defaultValue = buildDefaultValue(prop, undefined, tracker);
  if (prop.type === "object" || prop.type === "array") {
    if (!required && tracker.missesRequiredValue) return "";
    const fallback = prop.type === "array" ? [] : {};
    return JSON.stringify(defaultValue ?? fallback, null, 2);
  }
  return defaultValue;
};

function convertFormValues(
  values: Record<string, any>,
  actualSchema: InputSchema,
  schema: InputSchema,
): Record<string, any> {
  const convertedValues: Record<string, any> = {};
  const schemaToUse = actualSchema;

  Object.entries(values).forEach(([key, value]) => {
    const prop = schemaToUse.properties?.[key];
    if (prop && !isUnsetArgument(prop, value)) {
      switch (prop.type) {
        case "boolean":
          convertedValues[key] = value === "true" || value === true;
          break;
        case "number":
        case "integer": {
          const numericValue = Number(value);
          convertedValues[key] = Number.isNaN(numericValue)
            ? value
            : prop.type === "integer"
              ? Math.trunc(numericValue)
              : numericValue;
          break;
        }
        case "object":
        case "array": {
          try {
            const parsed = typeof value === "string" ? JSON.parse(value) : value;
            const isValidObject =
              prop.type === "object" && parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
            const isValidArray = prop.type === "array" && Array.isArray(parsed);
            if ((prop.type === "object" && isValidObject) || (prop.type === "array" && isValidArray)) {
              convertedValues[key] = parsed;
            } else {
              convertedValues[key] = value;
            }
          } catch {
            convertedValues[key] = value;
          }
          break;
        }
        case "string":
          convertedValues[key] = String(value);
          break;
        default:
          convertedValues[key] = value;
      }
    } else if (!isUnsetArgument(prop, value)) {
      convertedValues[key] = value;
    }
  });

  const isNestedParams = schema.properties?.params?.type === "object" && schema.properties.params.properties;

  return isNestedParams ? { params: convertedValues } : convertedValues;
}

export interface MCPToolArgumentsFormRef {
  getSubmitValues: () => Promise<Record<string, any>>;
}

interface MCPToolArgumentsFormProps {
  tool: MCPTool;
  className?: string;
}

const MCPToolArgumentsForm = forwardRef<MCPToolArgumentsFormRef, MCPToolArgumentsFormProps>(
  ({ tool, className }, ref) => {
    const { t } = useTranslation();
    const schema: InputSchema = useMemo(() => {
      if (typeof tool.inputSchema === "string") {
        return {
          type: "object",
          properties: {
            input: {
              type: "string",
              description: t("mcpToolArguments.stringSchemaDescription"),
            },
          },
          required: ["input"],
        };
      }
      return tool.inputSchema as InputSchema;
    }, [tool.inputSchema, t]);

    const actualSchema: InputSchema = useMemo(() => {
      if (schema.properties?.params?.type === "object" && schema.properties.params.properties) {
        return {
          type: "object",
          properties: schema.properties.params.properties,
          required: schema.properties.params.required || [],
        };
      }
      return schema;
    }, [schema]);

    const defaultValues = useMemo<ToolFormValues>(
      () => ({
        args: Object.entries(actualSchema.properties ?? {}).map(([key, prop]) =>
          getInitialValueForField(prop, actualSchema.required?.includes(key) ?? false),
        ),
      }),
      [actualSchema],
    );

    const isStringSchema = typeof tool.inputSchema === "string";
    const requiredMessages = isStringSchema ? STRING_SCHEMA_MESSAGES : {};
    const form = useForm<ToolFormValues>({
      defaultValues,
      resolver: buildResolver(actualSchema, requiredMessages, t),
    });
    const { reset } = form;

    useImperativeHandle(ref, () => ({
      getSubmitValues: async () => {
        const values = argumentValues(actualSchema, form.getValues());
        const errors = collectErrors(actualSchema, requiredMessages, values, t);
        if (Object.keys(errors).length > 0) {
          await form.trigger();
          return Promise.reject({
            errorFields: Object.entries(errors).map(([name, error]) => ({
              name: [name],
              errors: [error.message],
            })),
          });
        }
        return convertFormValues(values, actualSchema, schema);
      },
    }));

    React.useEffect(() => {
      reset(defaultValues);
    }, [reset, defaultValues, tool]);

    if (isStringSchema) {
      return (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void form.trigger();
          }}
          className={className}
        >
          <FieldGroup>
            <FormField
              control={form.control}
              name="args.0"
              label={
                <span>
                  {t("mcpToolArguments.input")} <span className="text-destructive">*</span>
                </span>
              }
            >
              {(field) => (
                <Input
                  {...field}
                  value={(field.value as string) ?? ""}
                  placeholder={t("mcpToolArguments.inputPlaceholder")}
                />
              )}
            </FormField>
          </FieldGroup>
        </form>
      );
    }

    if (!actualSchema.properties) {
      return (
        <form onSubmit={(event) => event.preventDefault()} className={className}>
          <div className="py-4 text-center text-sm text-muted-foreground">{t("mcpToolArguments.noParameters")}</div>
        </form>
      );
    }

    return (
      <TooltipProvider>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void form.trigger();
          }}
          className={className}
        >
          <FieldGroup>
            {Object.entries(actualSchema.properties).map(([key, prop], index) => {
              const required = actualSchema.required?.includes(key) ?? false;
              return (
                <FormField
                  key={`${tool.name}-${key}`}
                  control={form.control}
                  name={`args.${index}`}
                  label={labelFor(key, prop, required)}
                >
                  {(field) => {
                    if (prop.type === "string" && prop.enum) {
                      return (
                        <Select value={field.value ?? null} onValueChange={field.onChange}>
                          <SelectTrigger
                            id={field.id}
                            onBlur={field.onBlur}
                            aria-invalid={field["aria-invalid"]}
                            className="w-full"
                          >
                            <SelectValue placeholder={t("mcpToolArguments.selectKey", { key })}>
                              {field.value === "" ? t("mcpToolArguments.emptyString") : undefined}
                            </SelectValue>
                          </SelectTrigger>
                          <SelectContent>
                            {!required && (
                              <SelectItem value={null}>{t("mcpToolArguments.selectKey", { key })}</SelectItem>
                            )}
                            {prop.enum.map((v) => (
                              <SelectItem key={v} value={v}>
                                {v === "" ? t("mcpToolArguments.emptyString") : v}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      );
                    }
                    if (prop.type === "boolean") {
                      return (
                        <Select
                          items={
                            required
                              ? BOOLEAN_ITEMS.map((item) => ({ ...item, label: t(item.label) }))
                              : [
                                  { value: null, label: t("mcpToolArguments.selectKey", { key }) },
                                  ...BOOLEAN_ITEMS.map((item) => ({ ...item, label: t(item.label) })),
                                ]
                          }
                          value={field.value ?? null}
                          onValueChange={field.onChange}
                        >
                          <SelectTrigger
                            id={field.id}
                            onBlur={field.onBlur}
                            aria-invalid={field["aria-invalid"]}
                            className="w-full"
                          >
                            <SelectValue placeholder={t("mcpToolArguments.selectKey", { key })} />
                          </SelectTrigger>
                          <SelectContent>
                            {!required && (
                              <SelectItem value={null}>{t("mcpToolArguments.selectKey", { key })}</SelectItem>
                            )}
                            <SelectItem value={true}>{t("mcpToolArguments.booleanTrue")}</SelectItem>
                            <SelectItem value={false}>{t("mcpToolArguments.booleanFalse")}</SelectItem>
                          </SelectContent>
                        </Select>
                      );
                    }
                    if (prop.type === "number" || prop.type === "integer") {
                      return (
                        <Input
                          {...field}
                          type="number"
                          step={prop.type === "integer" ? 1 : undefined}
                          value={(field.value as number | string) ?? ""}
                          placeholder={prop.description || t("mcpToolArguments.enterKey", { key })}
                        />
                      );
                    }
                    if (prop.type === "object" || prop.type === "array") {
                      return (
                        <Textarea
                          {...field}
                          rows={prop.type === "object" ? 4 : 3}
                          value={(field.value as string) ?? ""}
                          spellCheck={false}
                          className="font-mono"
                          placeholder={
                            prop.description ||
                            (prop.type === "object"
                              ? t("mcpToolArguments.enterJsonObjectFor", { key })
                              : t("mcpToolArguments.enterJsonArrayFor", { key }))
                          }
                        />
                      );
                    }
                    return (
                      <Input
                        {...field}
                        value={(field.value as string) ?? ""}
                        placeholder={prop.description || t("mcpToolArguments.enterKey", { key })}
                      />
                    );
                  }}
                </FormField>
              );
            })}
          </FieldGroup>
        </form>
      </TooltipProvider>
    );
  },
);

MCPToolArgumentsForm.displayName = "MCPToolArgumentsForm";

export default MCPToolArgumentsForm;
