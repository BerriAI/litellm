import { useTranslation } from "react-i18next";

import { useSaveService, type KeySource, type ManagedService } from "@/app/(dashboard)/hooks/services/useServices";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { FieldGroup } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";

import { OptionSelect } from "./OptionSelect";
import { AddressFields, AllowedRequests, KeyFields } from "./ServiceFields";
import {
  EACH_PERSON,
  SERVICE_TYPES,
  SHARED_DEFAULT,
  serviceFormSchema,
  toDefinition,
  toFormValues,
} from "./serviceForm";
import { typeLabel } from "./serviceLabels";

const MAX_GUIDE_LENGTH = 4000;

interface ServiceEditorProps {
  readonly service: ManagedService | null;
  readonly sources: readonly KeySource[];
  readonly onClose: () => void;
}

export const ServiceEditor = ({ service, sources, onClose }: ServiceEditorProps) => {
  const { t } = useTranslation();
  const save = useSaveService();
  const isNew = service === null;
  const readOnly = service?.in_config_file ?? false;
  const form = useZodForm(serviceFormSchema(sources), { defaultValues: toFormValues(service?.definition ?? null) });
  const { control } = form;
  const [type, source] = form.watch(["type", "source"]);
  const title = isNew ? t("services.editor.createTitle") : service.definition.name;

  const submit = form.handleSubmit((values) => {
    const definition = toDefinition(values);
    save.mutate(
      { definition, isNew },
      {
        onSuccess: () => {
          toast.success(t("services.toasts.saved", { name: definition.name }));
          onClose();
        },
      },
    );
  });

  const changeType = (next: string, onChange: (value: string) => void) => {
    onChange(next);
    if (next === "postgres" && source === EACH_PERSON) form.setValue("source", SHARED_DEFAULT);
  };

  return (
    <Dialog open onOpenChange={(open) => !open && !save.isPending && onClose()}>
      <DialogContent
        showCloseButton={!save.isPending}
        className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-2xl"
      >
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        <form onSubmit={(event) => void submit(event)} className="space-y-6">
          {readOnly && (
            <Alert variant="info">
              <AlertDescription>{t("services.editor.readOnly")}</AlertDescription>
            </Alert>
          )}
          {save.error && (
            <Alert variant="error">
              <AlertDescription>{save.error.message}</AlertDescription>
            </Alert>
          )}
          <fieldset disabled={readOnly} className="min-w-0 space-y-6">
            <FieldGroup>
              <FormField
                control={control}
                name="name"
                label={t("services.fields.name")}
                description={t("services.hints.name")}
              >
                {(field) => <Input {...field} disabled={!isNew} />}
              </FormField>
              <FormField control={control} name="type" label={t("services.fields.type")}>
                {({ onChange, ...field }) => (
                  <OptionSelect
                    {...field}
                    disabled={!isNew}
                    onChange={(next) => changeType(next, onChange)}
                    options={SERVICE_TYPES.map((value) => ({ value, label: typeLabel(value, t) }))}
                  />
                )}
              </FormField>
              <AddressFields control={control} type={type} readOnly={readOnly} />
            </FieldGroup>
            <KeyFields control={control} type={type} source={source} sources={sources} isNew={isNew} />
            {type === "http" && <AllowedRequests control={control} readOnly={readOnly} />}
            <FieldGroup>
              <FormField
                control={control}
                name="howToUse"
                label={t("services.fields.howToUse")}
                description={t("services.hints.howToUse")}
              >
                {(field) => <Textarea {...field} rows={3} maxLength={MAX_GUIDE_LENGTH} />}
              </FormField>
              <FormField control={control} name="enabled" orientation="horizontal" label={t("services.fields.enabled")}>
                {({ value, onChange, ...field }) => (
                  <Switch {...field} checked={value} onCheckedChange={onChange} disabled={readOnly} />
                )}
              </FormField>
            </FieldGroup>
          </fieldset>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose} disabled={save.isPending}>
              {readOnly ? t("services.editor.close") : t("services.editor.cancel")}
            </Button>
            {!readOnly && (
              <Button type="submit" disabled={save.isPending} aria-busy={save.isPending}>
                {t("services.editor.save")}
              </Button>
            )}
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
};
