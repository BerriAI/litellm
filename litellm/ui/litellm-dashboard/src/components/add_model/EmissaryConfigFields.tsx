"use client";

import { useId } from "react";
import { useTranslation } from "react-i18next";
import { CheckIcon } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import {
  applyEmissaryPreset,
  chooseEmissaryRouterModel,
  emissaryModelGroups,
  routeEmissaryLabel,
  type EmissaryConfig,
  type EmissaryRouterModel,
} from "./emissary_config";

const EMISSARY_DOCS_URL = "https://docs.litellm.ai/docs/auto_router/optimize_classifier#use-emissary";
const NOT_ROUTED = "__not_routed__";

interface Choice {
  value: string;
  label: string;
}

interface Props {
  config: EmissaryConfig;
  onChange: (config: EmissaryConfig) => void;
  routerModels: readonly EmissaryRouterModel[];
  suggestedMapping: Readonly<Record<string, Readonly<Record<string, string>>>>;
  modelGroups: string[];
  routerName: string;
}

const numberOrUndefined = (text: string): number | undefined => (text === "" ? undefined : Number(text));

const routesSameLabels = (labels: readonly string[], config: EmissaryConfig): boolean =>
  labels.length === config.models.length && labels.every((label) => config.models.some((m) => m.label === label));

function ReleaseBadges({ routerModel }: { routerModel: EmissaryRouterModel | undefined }) {
  const { t } = useTranslation();
  return (
    <>
      {routerModel?.stage && routerModel.stage !== "stable" && (
        <Badge variant="secondary">{t("addModel.emissaryConfigFields.beta")}</Badge>
      )}
      {routerModel?.status && routerModel.status !== "active" && (
        <Badge variant="destructive">{t("addModel.emissaryConfigFields.deprecated")}</Badge>
      )}
    </>
  );
}

function ChoiceSelect({
  id,
  ariaLabel,
  value,
  choices,
  placeholder,
  onChange,
}: {
  id?: string;
  ariaLabel?: string;
  value: string | null;
  choices: Choice[];
  placeholder: string;
  onChange: (value: string) => void;
}) {
  return (
    <Select items={choices} value={value} onValueChange={(next) => next !== null && onChange(next)}>
      <SelectTrigger id={id} aria-label={ariaLabel} className="w-full min-w-0">
        <SelectValue placeholder={placeholder} />
      </SelectTrigger>
      <SelectContent>
        {choices.map((choice) => (
          <SelectItem key={choice.value} value={choice.value}>
            {choice.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

interface LabelRowProps {
  name: string;
  efforts: readonly string[];
  mapping: EmissaryConfig["models"][number] | undefined;
  suggestion: string | undefined;
  groups: Choice[];
  config: EmissaryConfig;
  onChange: (config: EmissaryConfig) => void;
}

function LabelRow({ name, efforts, mapping, suggestion, groups, config, onChange }: LabelRowProps) {
  const { t } = useTranslation();
  const current = mapping?.model_group;
  const choices = [
    { value: NOT_ROUTED, label: t("addModel.emissaryConfigFields.notRouted") },
    ...groups,
    ...(current && !groups.some((group) => group.value === current) ? [{ value: current, label: current }] : []),
  ];
  const setEffort = (effort_routing: boolean) =>
    onChange({
      ...config,
      models: config.models.map((entry) => (entry.label === name ? { ...entry, effort_routing } : entry)),
    });
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)_1.5rem_6rem] items-center gap-3">
      <span className="truncate text-sm">{name}</span>
      <ChoiceSelect
        ariaLabel={t("addModel.emissaryConfigFields.modelGroupFor", { label: name })}
        value={mapping ? current || null : NOT_ROUTED}
        choices={choices}
        placeholder={t("addModel.emissaryConfigFields.selectModelGroup")}
        onChange={(group) => onChange(routeEmissaryLabel(config, name, group === NOT_ROUTED ? null : group))}
      />
      <span>
        {current && current === suggestion && (
          <span role="img" aria-label={t("addModel.emissaryConfigFields.suggested")}>
            <CheckIcon aria-hidden className="size-4 text-green-600" />
          </span>
        )}
      </span>
      <Checkbox
        aria-label={t("addModel.emissaryConfigFields.effortRoutingFor", { label: name })}
        checked={mapping?.effort_routing ?? false}
        disabled={!mapping || efforts.length === 0}
        onCheckedChange={(checked) => setEffort(checked === true)}
      />
    </div>
  );
}

export default function EmissaryConfigFields({
  config,
  onChange,
  routerModels,
  suggestedMapping,
  modelGroups,
  routerName,
}: Props) {
  const { t } = useTranslation();
  const id = useId();
  const routerModel = routerModels.find((model) => model.id === config.router_model);
  const suggestions = suggestedMapping[config.router_model] ?? {};
  const presets = routerModel?.recommended.presets ?? [];
  const activePreset = presets.find(
    (preset) => preset.default === config.default && routesSameLabels(preset.models, config),
  );
  // A stored router model Emissary no longer lists still shows its mapped labels.
  const labels = routerModel?.models ?? config.models.map((mapping) => ({ name: mapping.label, efforts: [] }));
  const groups = emissaryModelGroups(modelGroups, routerName).map((group) => ({ value: group, label: group }));
  const routerModelChoices = [
    ...routerModels.map((model) => ({ value: model.id, label: model.display_name ?? model.id })),
    ...(config.router_model && !routerModel ? [{ value: config.router_model, label: config.router_model }] : []),
  ];
  const chooseRouterModel = (next: string) => {
    const chosen = routerModels.find((model) => model.id === next);
    if (chosen) onChange(chooseEmissaryRouterModel(config, chosen, suggestedMapping[chosen.id]));
  };
  return (
    <div className="space-y-6">
      <div className="grid gap-5 md:grid-cols-2">
        <div className="min-w-0 space-y-2">
          <div className="flex items-center gap-2">
            <label htmlFor={`${id}-router-model`} className="text-sm font-medium">
              {t("addModel.emissaryConfigFields.routerModel")}
            </label>
            <ReleaseBadges routerModel={routerModel} />
          </div>
          <Select
            items={routerModelChoices}
            value={config.router_model || null}
            onValueChange={(next) => next !== null && chooseRouterModel(next)}
          >
            <SelectTrigger id={`${id}-router-model`} className="w-full min-w-0">
              <SelectValue placeholder={t("addModel.emissaryConfigFields.selectRouterModel")} />
            </SelectTrigger>
            <SelectContent>
              {routerModels.map((model) => (
                <SelectItem key={model.id} value={model.id}>
                  <span className="flex items-center gap-2">
                    {model.display_name ?? model.id}
                    <ReleaseBadges routerModel={model} />
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {routerModel && presets.length > 0 && (
          <div className="min-w-0 space-y-2">
            <label htmlFor={`${id}-preset`} className="text-sm font-medium">
              {t("addModel.emissaryConfigFields.preset")}
            </label>
            <ChoiceSelect
              id={`${id}-preset`}
              value={activePreset?.name ?? null}
              choices={presets.map((preset) => ({ value: preset.name, label: preset.name }))}
              placeholder={t("addModel.emissaryConfigFields.customPreset")}
              onChange={(name) => onChange(applyEmissaryPreset(config, routerModel, name, suggestions))}
            />
          </div>
        )}
      </div>
      <div className="space-y-3">
        <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)_1.5rem_6rem] gap-3 text-sm font-medium text-muted-foreground">
          <span>{t("addModel.emissaryConfigFields.emissaryModel")}</span>
          <span>{t("addModel.emissaryConfigFields.modelGroup")}</span>
          <span />
          <span>{t("addModel.emissaryConfigFields.effortRouting")}</span>
        </div>
        {labels.map((label) => (
          <LabelRow
            key={label.name}
            name={label.name}
            efforts={label.efforts}
            mapping={config.models.find((mapping) => mapping.label === label.name)}
            suggestion={suggestions[label.name]}
            groups={groups}
            config={config}
            onChange={onChange}
          />
        ))}
      </div>
      <div className="grid gap-5 md:grid-cols-3">
        <div className="min-w-0 space-y-2">
          <label htmlFor={`${id}-default`} className="text-sm font-medium">
            {t("addModel.emissaryConfigFields.default")}
          </label>
          <ChoiceSelect
            id={`${id}-default`}
            value={config.models.some((mapping) => mapping.label === config.default) ? config.default : null}
            choices={config.models.map((mapping) => ({ value: mapping.label, label: mapping.label }))}
            placeholder={t("addModel.emissaryConfigFields.selectDefault")}
            onChange={(label) => onChange({ ...config, default: label })}
          />
        </div>
        <div className="min-w-0 space-y-2">
          <label htmlFor={`${id}-confidence`} className="text-sm font-medium">
            {t("addModel.emissaryConfigFields.confidence")}
          </label>
          <Input
            id={`${id}-confidence`}
            type="number"
            min={0}
            max={1}
            step={0.01}
            value={config.confidence ?? ""}
            onChange={(event) => onChange({ ...config, confidence: numberOrUndefined(event.target.value) })}
          />
        </div>
        <div className="flex items-center gap-3 pt-7">
          <Switch
            id={`${id}-zdr`}
            checked={config.is_zdr}
            onCheckedChange={(is_zdr) => onChange({ ...config, is_zdr })}
          />
          <label htmlFor={`${id}-zdr`} className="text-sm font-medium">
            {t("addModel.emissaryConfigFields.zeroDataRetention")}
          </label>
        </div>
      </div>
      <details className="rounded-lg border p-4">
        <summary className="cursor-pointer text-sm font-medium">{t("addModel.emissaryConfigFields.advanced")}</summary>
        <div className="mt-5 grid gap-5 md:grid-cols-3">
          <div className="min-w-0 space-y-2">
            <label htmlFor={`${id}-timeout`} className="text-sm font-medium">
              {t("addModel.emissaryConfigFields.timeoutMs")}
            </label>
            <Input
              id={`${id}-timeout`}
              type="number"
              min={1}
              step={1}
              value={config.timeout_ms}
              onChange={(event) => onChange({ ...config, timeout_ms: Number(event.target.value) })}
            />
          </div>
          <div className="flex items-center gap-3 pt-7">
            <Switch
              id={`${id}-breaker`}
              checked={config.circuit_breaker_enabled}
              onCheckedChange={(circuit_breaker_enabled) => onChange({ ...config, circuit_breaker_enabled })}
            />
            <label htmlFor={`${id}-breaker`} className="text-sm font-medium">
              {t("addModel.emissaryConfigFields.circuitBreaker")}
            </label>
          </div>
          <div className="min-w-0 space-y-2">
            <label htmlFor={`${id}-cooldown`} className="text-sm font-medium">
              {t("addModel.emissaryConfigFields.cooldownSeconds")}
            </label>
            <Input
              id={`${id}-cooldown`}
              type="number"
              min={0}
              step={1}
              value={config.circuit_breaker_cooldown_seconds}
              onChange={(event) =>
                onChange({ ...config, circuit_breaker_cooldown_seconds: Number(event.target.value) })
              }
            />
          </div>
        </div>
      </details>
      <p className="text-sm text-muted-foreground">
        {t("addModel.emissaryConfigFields.retryHint")}{" "}
        <a href={EMISSARY_DOCS_URL} target="_blank" rel="noopener noreferrer" className="underline">
          {t("addModel.emissaryConfigFields.docsLink")}
        </a>
      </p>
    </div>
  );
}
