import { Plus, Trash2 } from "lucide-react";
import { useFieldArray, useWatch, type Control } from "react-hook-form";
import { useTranslation } from "react-i18next";

import type { KeySource } from "@/app/(dashboard)/hooks/services/useServices";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { FieldDescription, FieldGroup, FieldLegend, FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

import { OptionSelect } from "./OptionSelect";
import {
  EACH_PERSON,
  keysInUse,
  MAX_KEYS,
  METHODS,
  NEW_KEY,
  NEW_RULE,
  SHARED_DEFAULT,
  type ServiceFormValues,
} from "./serviceForm";
import { sourceLabel } from "./serviceLabels";

interface FieldsProps {
  readonly control: Control<ServiceFormValues>;
}

const RemoveButton = ({ label, onClick }: { readonly label: string; readonly onClick: () => void }) => (
  <Button type="button" variant="ghost" size="icon-sm" aria-label={label} onClick={onClick}>
    <Trash2 />
  </Button>
);

interface AddressFieldsProps extends FieldsProps {
  readonly type: ServiceFormValues["type"];
  readonly readOnly: boolean;
}

export const AddressFields = ({ control, type, readOnly }: AddressFieldsProps) => {
  const { t } = useTranslation();
  if (type === "http") {
    return (
      <>
        <FormField control={control} name="url" label={t("services.fields.url")}>
          {(field) => <Input {...field} placeholder={codeSamples.services.url} />}
        </FormField>
        <FormField
          control={control}
          name="extraHosts"
          label={t("services.fields.extraHosts")}
          description={t("services.hints.extraHosts")}
        >
          {(field) => <Textarea {...field} rows={2} placeholder={codeSamples.services.extraHost} />}
        </FormField>
      </>
    );
  }
  return (
    <>
      <FormField control={control} name="host" label={t("services.fields.host")} description={t("services.hints.host")}>
        {(field) => <Input {...field} placeholder={codeSamples.services.host} />}
      </FormField>
      <FormField control={control} name="database" label={t("services.fields.database")}>
        {(field) => <Input {...field} />}
      </FormField>
      <FormField
        control={control}
        name="tls"
        orientation="horizontal"
        className="flex-wrap *:data-[slot=field-description]:basis-full"
        label={t("services.fields.tls")}
        description={t("services.hints.tls")}
      >
        {({ value, onChange, ...field }) => (
          <Switch {...field} checked={value} onCheckedChange={onChange} disabled={readOnly} />
        )}
      </FormField>
      <FormField
        control={control}
        name="caCert"
        label={t("services.fields.caCert")}
        description={t("services.hints.caCert")}
      >
        {(field) => <Textarea {...field} rows={3} className="font-mono text-xs" />}
      </FormField>
    </>
  );
};

interface KeyRowProps extends FieldsProps {
  readonly index: number;
  readonly shared: boolean;
  readonly onRemove?: () => void;
}

const KeyRow = ({ control, index, shared, onRemove }: KeyRowProps) => {
  const { t } = useTranslation();
  const place = useWatch({ control, name: `keys.${index}.place` });
  const places = [
    { value: "header", label: t("services.places.header") },
    { value: "basic", label: t("services.places.basic") },
    { value: "query", label: t("services.places.query") },
  ];
  return (
    <div className="flex items-start gap-2 rounded-md border border-border p-4">
      <div className="grid min-w-0 flex-1 gap-4 sm:grid-cols-2">
        <FormField control={control} name={`keys.${index}.place`} label={t("services.fields.place")}>
          {(field) => <OptionSelect {...field} options={places} />}
        </FormField>
        {place === "basic" ? (
          <FormField
            control={control}
            name={`keys.${index}.username`}
            label={t("services.fields.username")}
            description={t("services.hints.username")}
          >
            {(field) => <Input {...field} />}
          </FormField>
        ) : (
          <FormField
            control={control}
            name={`keys.${index}.name`}
            label={place === "header" ? t("services.fields.headerName") : t("services.fields.queryName")}
          >
            {(field) => <Input {...field} />}
          </FormField>
        )}
        {place === "header" && (
          <FormField control={control} name={`keys.${index}.prefix`} label={t("services.fields.prefix")}>
            {(field) => <Input {...field} placeholder={codeSamples.services.prefix} />}
          </FormField>
        )}
        {shared && (
          <FormField control={control} name={`keys.${index}.ref`} label={t("services.fields.ref")}>
            {(field) => <Input {...field} />}
          </FormField>
        )}
      </div>
      {onRemove && <RemoveButton label={t("services.editor.removeKey", { number: index + 1 })} onClick={onRemove} />}
    </div>
  );
};

const HttpKeys = ({ control, shared, source }: FieldsProps & { readonly shared: boolean; readonly source: string }) => {
  const { t } = useTranslation();
  const { fields, append, remove } = useFieldArray({ control, name: "keys" });
  const shown = keysInUse(source, fields);
  return (
    <>
      {shown.map((field, index) => (
        <KeyRow
          key={field.id}
          control={control}
          index={index}
          shared={shared}
          onRemove={shown.length > 1 ? () => remove(index) : undefined}
        />
      ))}
      {shared && fields.length < MAX_KEYS && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="self-start"
          onClick={() => append({ ...NEW_KEY, name: "", prefix: "" })}
        >
          <Plus />
          {t("services.editor.addKey")}
        </Button>
      )}
    </>
  );
};

interface KeyFieldsProps extends FieldsProps {
  readonly type: ServiceFormValues["type"];
  readonly source: string;
  readonly sources: readonly KeySource[];
  readonly isNew: boolean;
}

export const KeyFields = ({ control, type, source, sources, isNew }: KeyFieldsProps) => {
  const { t } = useTranslation();
  const shared = source !== EACH_PERSON;
  const names = new Set([
    SHARED_DEFAULT,
    ...sources.map(({ name }) => name),
    ...(type === "http" ? [EACH_PERSON] : []),
    source,
  ]);
  const prefixes = sources.find(({ name }) => name === source)?.prefixes ?? [];

  const sourceHint = () => {
    if (!shared) return isNew ? t("services.hints.eachPerson") : t("services.hints.eachPersonEdit");
    if (prefixes.length > 0) return t("services.hints.prefixes", { prefixes: prefixes.join(", ") });
    return t("services.hints.noPrefixes");
  };

  return (
    <FieldSet>
      <FieldLegend>{t("services.sections.key")}</FieldLegend>
      <FieldGroup>
        <FormField control={control} name="source" label={t("services.fields.source")} description={sourceHint()}>
          {(field) => (
            <OptionSelect {...field} options={[...names].map((value) => ({ value, label: sourceLabel(value, t) }))} />
          )}
        </FormField>
        {type === "http" ? (
          <HttpKeys control={control} shared={shared} source={source} />
        ) : (
          <>
            <FormField control={control} name="usernameRef" label={t("services.fields.usernameRef")}>
              {(field) => <Input {...field} />}
            </FormField>
            <FormField control={control} name="passwordRef" label={t("services.fields.passwordRef")}>
              {(field) => <Input {...field} />}
            </FormField>
          </>
        )}
      </FieldGroup>
    </FieldSet>
  );
};

export const AllowedRequests = ({ control, readOnly }: FieldsProps & { readonly readOnly: boolean }) => {
  const { t } = useTranslation();
  const { fields, append, remove } = useFieldArray({ control, name: "rules" });
  return (
    <FieldSet>
      <FieldLegend>{t("services.sections.requests")}</FieldLegend>
      <FieldDescription>{t("services.hints.requests")}</FieldDescription>
      <FieldGroup>
        {fields.map((field, index) => (
          <div key={field.id} className="flex items-start gap-2 rounded-md border border-border p-4">
            <FieldGroup className="min-w-0 flex-1 gap-4">
              <FormField control={control} name={`rules.${index}.methods`} label={t("services.fields.methods")}>
                {({ value, onChange, name: _name, ref: _ref, ...rest }) => (
                  <ToggleGroup
                    {...rest}
                    multiple
                    variant="outline"
                    size="sm"
                    className="flex-wrap"
                    aria-label={t("services.fields.methods")}
                    value={value}
                    onValueChange={onChange}
                    disabled={readOnly}
                  >
                    {METHODS.map((method) => (
                      <ToggleGroupItem
                        key={method}
                        value={method}
                        className="aria-pressed:bg-primary aria-pressed:text-primary-foreground"
                      >
                        {method}
                      </ToggleGroupItem>
                    ))}
                  </ToggleGroup>
                )}
              </FormField>
              <FormField
                control={control}
                name={`rules.${index}.paths`}
                label={t("services.fields.paths")}
                description={t("services.hints.paths")}
              >
                {(control) => <Textarea {...control} rows={2} className="font-mono text-xs" />}
              </FormField>
              <FormField
                control={control}
                name={`rules.${index}.needsApproval`}
                orientation="horizontal"
                label={t("services.fields.needsApproval")}
              >
                {({ value, onChange, ...rest }) => (
                  <Switch {...rest} checked={value} onCheckedChange={onChange} disabled={readOnly} />
                )}
              </FormField>
            </FieldGroup>
            {fields.length > 1 && (
              <RemoveButton
                label={t("services.editor.removeRule", { number: index + 1 })}
                onClick={() => remove(index)}
              />
            )}
          </div>
        ))}
        <Button type="button" variant="outline" size="sm" className="self-start" onClick={() => append(NEW_RULE)}>
          <Plus />
          {t("services.editor.addRule")}
        </Button>
      </FieldGroup>
    </FieldSet>
  );
};
