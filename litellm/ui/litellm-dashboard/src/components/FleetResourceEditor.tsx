import { type FormEvent, useLayoutEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/ui/alert";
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
import { ControlPlaneError, type ControlPlaneApi } from "@/lib/http/controlPlane";
import { ErrorNotice } from "./ControlPlaneShared";
import {
  field,
  type ConfigError,
  type ConfigResult,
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

type Submission = {
  dataplanes: string[];
  save: () => Promise<{ id: string; name: string }>;
};

function prepareSubmission(api: ControlPlaneApi, draft: FleetDraft, form: FormData): ConfigResult<Submission> {
  if (draft.mode === "adopt") {
    const targets = targetSelection(form);
    if (!targets.ok) return targets;
    const name = field(form, "name");
    const dataplanes = targets.value;
    return {
      ok: true,
      value: {
        dataplanes,
        save: async () =>
          draft.kind === "model"
            ? savedModel(await api.adoptModel({ model_name: name, dataplanes }))
            : savedKey(await api.adoptKey({ key_alias: name, dataplanes })),
      },
    };
  }
  if (draft.kind === "model") {
    const id =
      draft.mode === "define" ? modelIdentifier(form) : { ok: true as const, value: draft.detail.fleet_model_id };
    if (!id.ok) return id;
    const config = modelConfiguration(form);
    if (!config.ok) return config;
    return {
      ok: true,
      value: {
        dataplanes: config.value.dataplanes,
        save: async () =>
          savedModel(
            draft.mode === "define"
              ? await api.defineModel(id.value, config.value)
              : await api.saveModel(id.value, { ...config.value, expected_revision: draft.detail.revision }),
          ),
      },
    };
  }
  const config = keyConfiguration(form);
  if (!config.ok) return config;
  return {
    ok: true,
    value: {
      dataplanes: config.value.dataplanes,
      save: async () =>
        savedKey(
          await api.saveKey(draft.detail.fleet_key_id, { ...config.value, expected_revision: draft.detail.revision }),
        ),
    },
  };
}

function savedModel(result: Awaited<ReturnType<ControlPlaneApi["saveModel"]>>) {
  return { id: result.fleet_model_id, name: result.model_name };
}

function savedKey(result: Awaited<ReturnType<ControlPlaneApi["saveKey"]>>) {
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

function useFleetSaveErrors(mode: FleetDraft["mode"], configError: ConfigError | undefined, error: Error | null) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const formError: ConfigError | "duplicateModelId" | undefined =
    configError ??
    (mode === "define" &&
    error instanceof ControlPlaneError &&
    error.problemType === "urn:litellm:error:fleet-model-id-exists"
      ? "duplicateModelId"
      : undefined);
  const saveError =
    error instanceof ControlPlaneError &&
    error.status === 409 &&
    error.problemType === "urn:litellm:error:fleet-revision-conflict"
      ? new Error(t("fleetManagement.staleEdit"))
      : error;
  return { formError, saveError };
}

function FleetSaveError({ mode, error }: { mode: FleetDraft["mode"]; error: Error | null }) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  if (!(error instanceof ControlPlaneError) || error.conflicts.length === 0) {
    return <ErrorNotice error={error} />;
  }
  return (
    <Alert role="alert" variant="destructive">
      <AlertDescription>
        <p>{t(mode === "adopt" ? "fleetManagement.adoptionFailed" : "fleetManagement.saveFailed")}</p>
        <ul className="list-inside list-disc">
          {error.conflicts.map(({ dataplane_id, reason }) => (
            <li key={dataplane_id}>{t("fleetManagement.dataplaneConflict", { dataplane: dataplane_id, reason })}</li>
          ))}
        </ul>
      </AlertDescription>
    </Alert>
  );
}

export function FleetResourceEditor({ draft, api, dataplanes, onClose, onSaved }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const [configError, setConfigError] = useState<ConfigError>();
  const [confirmation, setConfirmation] = useState<{ removed: string[]; submission: Submission }>();
  const backButton = useRef<HTMLButtonElement>(null);
  const saveButton = useRef<HTMLButtonElement>(null);
  const restoreSaveFocus = useRef(false);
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
    mutationFn: (submission: Submission) => submission.save(),
    onSuccess: ({ id, name }) => onSaved(id, name),
  });
  const { formError, saveError } = useFleetSaveErrors(mode, configError, save.error);

  useLayoutEffect(() => {
    if (confirmation) backButton.current?.focus();
    else if (restoreSaveFocus.current) {
      restoreSaveFocus.current = false;
      saveButton.current?.focus();
    }
  }, [confirmation]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (confirmation || save.isPending) return;
    save.reset();
    const submission = prepareSubmission(api, draft, new FormData(event.currentTarget));
    setConfigError(submission.ok ? undefined : submission.error);
    if (!submission.ok) return;
    const removed = selected.filter((target) => !submission.value.dataplanes.includes(target));
    if (removed.length) setConfirmation({ removed, submission: submission.value });
    else save.mutate(submission.value);
  }

  function back() {
    restoreSaveFocus.current = true;
    save.reset();
    setConfirmation(undefined);
  }

  return (
    <Dialog open onOpenChange={(open) => !open && !save.isPending && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t(confirmation ? "fleetManagement.confirmRemoval" : titles[mode])}</DialogTitle>
          {confirmation ? (
            <DialogDescription>
              {t(isModel ? "fleetManagement.removeModelWarning" : "fleetManagement.removeKeyWarning")}
            </DialogDescription>
          ) : (
            mode !== "adopt" && <DialogDescription>{t("fleetManagement.rateHint")}</DialogDescription>
          )}
        </DialogHeader>
        <form onSubmit={submit} className="space-y-4" hidden={Boolean(confirmation)}>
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
          {formError ? (
            <p role="alert" className="text-destructive">
              {t(`fleetManagement.${formError}`)}
            </p>
          ) : (
            !confirmation && <FleetSaveError mode={mode} error={saveError} />
          )}
          <DialogFooter>
            <Button type="button" variant="outline" disabled={save.isPending} onClick={onClose}>
              {t("cancel")}
            </Button>
            <Button ref={saveButton} type="submit" disabled={save.isPending || targets.length === 0}>
              {t("save")}
            </Button>
          </DialogFooter>
        </form>
        {confirmation && (
          <>
            <ul className="list-inside list-disc">
              {confirmation.removed.map((target) => (
                <li key={target}>{target}</li>
              ))}
            </ul>
            <FleetSaveError mode={mode} error={saveError} />
            <DialogFooter>
              <Button ref={backButton} type="button" variant="outline" disabled={save.isPending} onClick={back}>
                {t("fleetManagement.back")}
              </Button>
              <Button
                type="button"
                variant="destructive"
                disabled={save.isPending}
                onClick={() => save.mutate(confirmation.submission)}
              >
                {t("fleetManagement.removeAndSave")}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
