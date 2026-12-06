import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { parseAsString, useQueryState } from "nuqs";
import { ExternalLink, FileCode2 } from "lucide-react";
import { PageTabs, PageTabsList, PageTabsTrigger, PageTabsContent } from "@/components/shared/Page";
import CopyButton from "@/components/shared/CopyButton";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { productNames } from "@/i18n/untranslated/productNames";
import { getGatewayBaseUrl } from "@/components/networking";
import {
  catalogFilename,
  clients,
  configurationFile,
  copyCatalog,
  setupGuide,
  type Client,
  type ClientModels,
} from "./clientFiles";

function SetupFiles({
  file,
  catalog,
  client,
  fixed,
}: {
  file: ReturnType<typeof configurationFile>;
  catalog?: string;
  client: Client;
  fixed: boolean;
}) {
  const { t } = useTranslation();
  return (
    <section className="space-y-3 rounded-lg border p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold">{t("clientConfiguration.files")}</h2>
        <a
          href={`https://docs.litellm.ai/docs/proxy/client_setup/${setupGuide[client]}`}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-sm text-muted-foreground underline hover:text-foreground"
        >
          {t("clientConfiguration.guide")}
          <ExternalLink size={13} />
        </a>
      </div>
      <p className="text-sm text-muted-foreground">
        {t(`clientConfiguration.${client}`)}{" "}
        {client === "claudeCode" &&
          t(fixed ? "clientConfiguration.claudeFixedHint" : "clientConfiguration.claudeDiscoveryHint")}
        {client === "claudeDesktop" &&
          t(fixed ? "clientConfiguration.desktopFixedHint" : "clientConfiguration.desktopDiscoveryHint")}
      </p>
      <div className="flex items-center gap-2">
        <FileCode2 size={16} />
        <code className="flex-1 text-sm">{file.name}</code>
        <CopyButton key={file.text} variant="action" label={t("clientConfiguration.copy")} value={file.text} />
      </div>
      <pre className="overflow-auto rounded-md bg-muted p-4 text-xs">
        <code>{file.text}</code>
      </pre>
      {catalog && (
        <div className="space-y-2 border-t pt-3">
          <div className="flex items-center gap-2">
            <FileCode2 size={16} />
            <code className="flex-1 text-sm">{catalogFilename}</code>
            <CopyButton variant="action" label={t("clientConfiguration.catalog")} value={catalog} />
          </div>
          <p className="text-sm text-muted-foreground">
            {t(fixed ? "clientConfiguration.personalCatalogHint" : "clientConfiguration.catalogHint")}
          </p>
        </div>
      )}
    </section>
  );
}

type Props = {
  mode: "all" | "selected";
  onModeChange: (value: "all" | "selected") => void;
  client: Client;
  onClientChange: (value: Client) => void;
  data?: ClientModels;
  personal: boolean;
  status: "teamsError" | "noScope" | "error" | "loading" | "empty" | null;
};

function useModelOptions(models: ClientModels["models"]) {
  const { t, i18n } = useTranslation();
  return models.map(({ id, contextWindow, maxContextWindow }) => ({
    value: id,
    label: id,
    description: contextWindow
      ? t(maxContextWindow ? "clientConfiguration.contextMax" : "clientConfiguration.contextTokens", {
          window: contextWindow.toLocaleString(i18n.language),
          max: maxContextWindow?.toLocaleString(i18n.language),
        })
      : undefined,
  }));
}

function useModelExport({ mode, client, data, personal, status }: Props) {
  const [defaultModel, setDefaultModel] = useQueryState("model", parseAsString);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const curated = mode === "selected";
  const models = data?.models ?? [];
  const byId = new Map(models.map((row) => [row.id, row]));
  const selected = selectedIds.map((id) => byId.get(id)).filter((row) => row !== undefined);
  const included = curated ? selected : models;
  const fixedModels = curated || personal ? included : undefined;
  const model = included.find((row) => row.id === defaultModel)?.id ?? included[0]?.id;
  const file =
    !status && model
      ? configurationFile(client, new URL(getGatewayBaseUrl(), window.location.origin).href, model, fixedModels)
      : null;
  const catalog = useMemo(
    () => (data?.catalog ? copyCatalog(data.catalog, curated ? new Set(selectedIds) : undefined) : undefined),
    [data, curated, selectedIds],
  );
  return { models, selected, setSelectedIds, curated, file, catalog, fixedModels, model, setDefaultModel };
}

export function ClientSetup(props: Props) {
  const { mode, onModeChange, client, onClientChange, personal, status } = props;
  const { t } = useTranslation();
  const { models, selected, setSelectedIds, curated, file, catalog, fixedModels, model, setDefaultModel } =
    useModelExport(props);
  const options = useModelOptions(models);
  return (
    <PageTabs
      value={client}
      onValueChange={(value) => {
        onClientChange(value as Client);
      }}
    >
      <PageTabsList aria-label={t("clientConfiguration.client")}>
        {clients.map((item) => (
          <PageTabsTrigger key={item} value={item}>
            {productNames[item]}
          </PageTabsTrigger>
        ))}
      </PageTabsList>
      <PageTabsContent value={client}>
        <section className="space-y-3">
          <h2 className="text-base font-semibold">
            {t(client === "claudeDesktop" ? "clientConfiguration.gatewayModels" : "clientConfiguration.models")}
          </h2>
          <RadioGroup
            className="flex flex-wrap gap-4"
            value={mode}
            onValueChange={(value) => onModeChange(value === "selected" ? "selected" : "all")}
            aria-label={t("clientConfiguration.modelSelection")}
          >
            <label className="flex items-center gap-2 text-sm">
              <RadioGroupItem value="all" />
              {t(personal ? "clientConfiguration.allVerified" : "clientConfiguration.allDiscovery")}
            </label>
            <label className="flex items-center gap-2 text-sm">
              <RadioGroupItem value="selected" />
              {t("clientConfiguration.selectedModels")}
            </label>
          </RadioGroup>
          {status && (
            <p role="status" className="text-sm text-muted-foreground">
              {t(`clientConfiguration.${status}`)}
            </p>
          )}
          {!status && curated && (
            <>
              <MultiSelect
                value={selected.map((row) => row.id)}
                onValueChange={setSelectedIds}
                options={options}
                placeholder={t("clientConfiguration.searchModels")}
              />
              {!selected.length && (
                <p role="status" className="text-sm text-muted-foreground">
                  {t("clientConfiguration.selectAtLeastOne")}
                </p>
              )}
            </>
          )}
          {!status && !curated && (
            <ul className="flex max-h-52 flex-wrap gap-2 overflow-auto">
              {models.map(({ id: name }) => (
                <li key={name}>
                  {client === "claudeDesktop" ? (
                    <code className="text-sm">{name}</code>
                  ) : (
                    <button
                      type="button"
                      aria-pressed={name === model}
                      onClick={() => void setDefaultModel(name)}
                      className="rounded-md border px-2.5 py-1 font-mono text-xs hover:bg-muted aria-pressed:border-primary aria-pressed:bg-muted"
                    >
                      {name}
                    </button>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>
        {file && <SetupFiles client={client} file={file} catalog={catalog} fixed={!!fixedModels} />}
      </PageTabsContent>
    </PageTabs>
  );
}
