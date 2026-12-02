import type { FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import type { ControlPlaneApi } from "@/lib/http/controlPlane";
import { ErrorNotice } from "./ControlPlaneShared";
import {
  field,
  FleetConfigurationError,
  type FleetDraft,
  keyConfiguration,
  modelConfiguration,
  modelIdentifier,
  targetSelection,
} from "./fleetConfiguration";

type Props = {
  draft: FleetDraft;
  api: ControlPlaneApi;
  dataplanes: readonly string[];
  onClose: () => void;
  onSaved: (id: string, name: string) => void;
};

async function saveDraft(api: ControlPlaneApi, draft: FleetDraft, form: FormData) {
  if (draft.kind === "model") {
    const result =
      draft.mode === "adopt"
        ? await api.adoptModel({ model_name: field(form, "name"), dataplanes: targetSelection(form) })
        : await api.saveModel(
            draft.mode === "define" ? modelIdentifier(form) : draft.detail.fleet_model_id,
            modelConfiguration(form),
          );
    return { id: result.fleet_model_id, name: result.model_name };
  }
  const result =
    draft.mode === "adopt"
      ? await api.adoptKey({ key_alias: field(form, "name"), dataplanes: targetSelection(form) })
      : await api.saveKey(draft.detail.fleet_key_id, keyConfiguration(form));
  return { id: result.fleet_key_id, name: result.key_alias };
}

const formatLimit = (value: number | null | undefined) => (value === undefined ? "" : String(value));

function FleetResourceFields({ draft }: Pick<Props, "draft">) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const { kind, mode } = draft;
  const isModel = kind === "model";
  const model = draft.kind === "model" && draft.mode === "edit" ? draft.detail : undefined;
  const key = draft.kind === "key" && draft.mode === "edit" ? draft.detail : undefined;
  return (
    <>
      {mode === "define" && (
        <label className="grid gap-1">
          {t("fleetManagement.modelId")}
          <Input name="id" required maxLength={128} />
        </label>
      )}
      {(isModel || mode === "adopt") && (
        <label className="grid gap-1">
          {t(isModel ? "fleetManagement.modelName" : "fleetManagement.keyAlias")}
          <Input name="name" defaultValue={model?.model_name} required />
        </label>
      )}
      {isModel && mode !== "adopt" && (
        <label className="grid gap-1">
          {t("fleetManagement.parameters")}
          <Textarea
            name="parameters"
            rows={5}
            required
            defaultValue={JSON.stringify(model?.desired?.litellm_params ?? { model: "" }, null, 2)}
          />
          <span className="text-muted-foreground">{t("fleetManagement.parametersHint")}</span>
        </label>
      )}
      {mode !== "adopt" && <RateFields draft={draft} />}
      {key && <KeyLimitFields limits={key.desired} />}
    </>
  );
}

function KeyLimitFields({
  limits,
}: {
  limits: Extract<FleetDraft, { kind: "key"; mode: "edit" }>["detail"]["desired"];
}) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const models = limits?.models;
  return (
    <>
      <label className="grid gap-1">
        {t("fleetManagement.maxBudget")}
        <Input name="budget" defaultValue={formatLimit(limits?.max_budget)} />
      </label>
      <label className="grid gap-1">
        {t("fleetManagement.allowedModels")}
        <Textarea name="models" defaultValue={models?.length === 0 ? "[]" : models?.join("\n")} />
        <span className="text-muted-foreground">{t("fleetManagement.modelListHint")}</span>
      </label>
    </>
  );
}

function RateFields({ draft }: Pick<Props, "draft">) {
  const model = draft.kind === "model" && draft.mode === "edit" ? draft.detail.desired : undefined;
  const key = draft.kind === "key" && draft.mode === "edit" ? draft.detail.desired : undefined;
  const tpm = draft.kind === "model" ? model?.tpm : key?.tpm_limit;
  const rpm = draft.kind === "model" ? model?.rpm : key?.rpm_limit;
  return (
    <div className="grid grid-cols-2 gap-3">
      <label className="grid gap-1">
        TPM
        <Input name="tpm" defaultValue={formatLimit(tpm)} />
      </label>
      <label className="grid gap-1">
        RPM
        <Input name="rpm" defaultValue={formatLimit(rpm)} />
      </label>
    </div>
  );
}

export function FleetResourceEditor({ draft, api, dataplanes, onClose, onSaved }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const { kind, mode } = draft;
  const isModel = kind === "model";
  const key = draft.kind === "key" && draft.mode === "edit" ? draft.detail : undefined;
  const selected = mode === "edit" ? draft.detail.dataplanes : [];
  const targets = key ? key.adopted_dataplanes : [...new Set([...dataplanes, ...selected])];
  const titles = {
    define: "fleetManagement.defineModel",
    adopt: isModel ? "fleetManagement.adoptModel" : "fleetManagement.adoptKey",
    edit: isModel ? "fleetManagement.editModel" : "fleetManagement.editKey",
  } as const;
  const save = useMutation({
    mutationFn: (form: FormData) => saveDraft(api, draft, form),
    onSuccess: ({ id, name }) => onSaved(id, name),
  });

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    save.mutate(new FormData(event.currentTarget));
  }

  return (
    <Dialog open onOpenChange={(open) => !open && !save.isPending && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t(titles[mode])}</DialogTitle>
          {mode !== "adopt" && <DialogDescription>{t("fleetManagement.rateHint")}</DialogDescription>}
        </DialogHeader>
        <form onSubmit={submit} className="space-y-4">
          <FleetResourceFields draft={draft} />
          <fieldset className="grid gap-2">
            <legend className="mb-2 font-medium">{t("fleetManagement.targets")}</legend>
            {targets.length === 0 && <p>{t("fleetManagement.noTargets")}</p>}
            {targets.map((target) => (
              <label key={target} className="flex items-center gap-2">
                <input type="checkbox" value={target} name="dataplanes" defaultChecked={selected.includes(target)} />
                {target}
              </label>
            ))}
          </fieldset>
          {save.error instanceof FleetConfigurationError ? (
            <p role="alert" className="text-destructive">
              {t(`fleetManagement.${save.error.code}`)}
            </p>
          ) : (
            <ErrorNotice error={save.error} />
          )}
          <DialogFooter>
            <Button type="button" variant="outline" disabled={save.isPending} onClick={onClose}>
              {t("cancel")}
            </Button>
            <Button type="submit" disabled={save.isPending || targets.length === 0}>
              {t("save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
