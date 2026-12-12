import { useTerminology } from "@/contexts/TerminologyContext";
import type { ParseKeys } from "i18next";
import React, { useId, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Kbd } from "@/components/ui/kbd";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { CopyIcon, Zap, Terminal, Code, CheckIcon, ExternalLinkIcon, Info, KeyIcon, ServerIcon } from "lucide-react";
import { getGatewayBaseUrl, getProxyBaseUrl } from "@/components/networking";
import useProxySettings from "@/app/(dashboard)/hooks/proxySettings/useProxySettings";
import { copyToClipboard as utilCopyToClipboard } from "@/utils/dataUtils";
import { productNames } from "@/i18n/untranslated/productNames";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { useUrlTab } from "@/hooks/useUrlTab";

import { AGENTS, agentConfiguration, buildAgentSetupPrompt, type AgentClient } from "./agentSetup";
import { Textarea } from "@/components/ui/textarea";
import { uiHref } from "@/utils/uiHref";
import { useQueryState, parseAsString } from "nuqs";

const CONNECT_CLIENTS = ["codex", "desktop", "claude", "cursor", "http", "litellm", "openai"] as const;
const AGENT_IDS = ["claude", "codex", "desktop", "cursor"] as const;

interface CodeBlockProps {
  code: string;
  title?: string;
  className?: string;
}

interface FeatureCardProps {
  icon: React.ReactNode;
  titleKey: ParseKeys;
  description: string;
  children: React.ReactNode | ((serverHeader: string) => React.ReactNode);
  serverName?: string;
  accessGroups?: string[];
}

const FeatureCard: React.FC<FeatureCardProps> = ({
  icon,
  titleKey,
  description,
  children,
  serverName,
  accessGroups = ["dev-group"],
}) => {
  const { t } = useTranslation();
  const [useServerHeader, setUseServerHeader] = useState(false);
  const serverHeaderToggleId = useId();

  const serverAndGroups = [serverName?.replace(/\s+/g, "_"), ...accessGroups].join(",");
  const serverHeader = useServerHeader ? `,\n                "x-mcp-servers": ${JSON.stringify(serverAndGroups)}` : "";

  return (
    <Card>
      <CardContent>
        <div className="flex items-center gap-3 mb-3">
          <span className="p-2 rounded-lg bg-muted">{icon}</span>
          <div>
            <h5 className="mb-0 text-base font-semibold text-foreground">{t(titleKey)}</h5>
            <span className="text-muted-foreground">{description}</span>
          </div>
        </div>
        {serverName && typeof children === "function" && (
          <div className="mb-4">
            <div className="flex items-center gap-2 mb-2">
              <Switch
                id={serverHeaderToggleId}
                size="sm"
                checked={useServerHeader}
                onCheckedChange={setUseServerHeader}
              />
              <Label htmlFor={serverHeaderToggleId} className="font-normal leading-normal">
                <Trans i18nKey="mcpServers.connect.featureCard.serverHeaderToggle" components={{ code: <code /> }} />
              </Label>
            </div>
            {useServerHeader && (
              <Alert className="mt-2" variant="info">
                <Info />
                <AlertTitle>{t("mcpServers.connect.featureCard.optionsTitle")}</AlertTitle>
                <AlertDescription>
                  <div>
                    <p>
                      <Trans
                        i18nKey="mcpServers.connect.featureCard.optionServer"
                        components={{
                          strong: <strong />,
                          code: <code />,
                          server: <>{serverName.replace(/\s+/g, "_")}</>,
                        }}
                      />
                    </p>
                    <p>
                      <Trans
                        i18nKey="mcpServers.connect.featureCard.optionGroup"
                        values={{ group: "dev-group" }}
                        components={{ strong: <strong />, code: <code /> }}
                      />
                    </p>
                    <p className="mt-2 text-sm text-muted-foreground">
                      <Trans
                        i18nKey="mcpServers.connect.featureCard.optionMix"
                        values={{ example: "Server1,dev-group" }}
                        components={{ code: <code /> }}
                      />
                    </p>
                  </div>
                </AlertDescription>
              </Alert>
            )}
          </div>
        )}
        {typeof children === "function" ? children(serverHeader) : children}
      </CardContent>
    </Card>
  );
};

const CodeBlock: React.FC<CodeBlockProps> = ({ code, title, className = "" }) => {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  const copyLabel = title ? t("labeledField.copy", { label: title }) : t("mcpServers.agentSetup.copySnippet");

  const copyCode = async () => {
    if (!(await utilCopyToClipboard(code))) return;
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="min-w-0 space-y-1.5">
      {title && <p className="font-medium">{title}</p>}
      <div className={`relative rounded-md border bg-muted/40 ${className}`}>
        <Button
          variant="ghost"
          size="icon-xs"
          aria-label={copied ? t("mcpServers.agentSetup.copied") : copyLabel}
          onClick={copyCode}
          className="absolute right-1.5 top-1.5 text-muted-foreground"
        >
          {copied ? <CheckIcon /> : <CopyIcon />}
        </Button>
        <pre className="whitespace-pre-wrap p-3 pr-10 font-mono text-xs leading-relaxed [overflow-wrap:anywhere]">
          {code}
        </pre>
      </div>
    </div>
  );
};

const StepCard: React.FC<{
  step: number;
  title: string;
  children: React.ReactNode;
}> = ({ step, title, children }) => (
  <div className="flex gap-4">
    <div className="shrink-0">
      <div className="w-8 h-8 bg-info text-info-foreground rounded-full flex items-center justify-center text-sm font-semibold">
        {step}
      </div>
    </div>
    <div className="flex-1">
      <strong className="mb-2 block font-semibold text-foreground">{title}</strong>
      {children}
    </div>
  </div>
);

const resolveSnippetBaseUrl = (configured: string | null | undefined, fallback: string): string => {
  const trimmed = configured?.trim();
  if (!trimmed || !URL.canParse(trimmed)) return fallback;
  const url = new URL(trimmed);
  if (url.username || url.password || url.search || url.hash) return fallback;
  const isHttp = url.protocol === "http:";
  if (!isHttp && url.protocol !== "https:") return fallback;
  if (isHttp && fallback.startsWith("https://")) return fallback;
  if (/[{}]/.test(url.hostname)) return fallback;
  return url.href.replace(/'/g, "%27").replace(/\/+$/, "");
};

function mcpEndpoint(baseUrl: string, toolset: string | null) {
  const base = baseUrl || (typeof window === "undefined" ? "" : window.location.origin);
  const scope = toolset ? "/toolset/" + encodeURIComponent(toolset).replaceAll("'", "%27") : "";
  return base.replace(/\/+$/, "") + scope + "/mcp";
}

interface MCPConnectProps {
  canAddPreset?: boolean;
  toolsets?: readonly { toolset_name: string }[];
  accessToken: string | null;
  currentServerAccessGroups?: string[];
}

const MCPConnect: React.FC<MCPConnectProps> = ({
  accessToken,
  currentServerAccessGroups = [],
  toolsets = [],
  canAddPreset = false,
}) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const docBaseUrl = useProxySettings(accessToken).LITELLM_UI_API_DOC_BASE_URL;
  const proxyBaseUrl = resolveSnippetBaseUrl(docBaseUrl, getProxyBaseUrl());
  const gatewayBaseUrl = resolveSnippetBaseUrl(docBaseUrl, getGatewayBaseUrl());
  const [connectClient, setConnectClient] = useUrlTab(CONNECT_CLIENTS, "http", "connect_client");

  const apiClient = connectClient === "litellm" || connectClient === "openai";
  const httpClient = apiClient ? "http" : connectClient;
  const [toolset, setToolset] = useQueryState("toolset", parseAsString);
  const endpoint = mcpEndpoint(toolset ? gatewayBaseUrl : proxyBaseUrl, toolset);
  const proxyToolUrl = toolset ? `litellm_proxy/mcp/${toolset}` : "litellm_proxy";
  const promptDetails = React.useRef<HTMLDetailsElement>(null);
  const promptField = React.useRef<HTMLTextAreaElement>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const changeClient = (client: (typeof CONNECT_CLIENTS)[number]) => {
    setCopiedPrompt(false);
    setConnectClient(client);
  };
  const promptFor = (agent: AgentClient) => {
    const absolute = (path: string) => new URL(uiHref(path), window.location.origin).href;
    return buildAgentSetupPrompt(agent, endpoint, {
      connections: absolute("connect/"),
      servers: absolute("mcp-servers/"),
      canAddPreset,
    });
  };
  const copyPrompt = async (agent: AgentClient) => {
    const prompt = promptFor(agent);
    if (!(await utilCopyToClipboard(prompt))) {
      if (promptDetails.current) promptDetails.current.open = true;
      promptField.current?.focus();
      promptField.current?.select();
      return;
    }
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 2000);
  };
  const liteLLMProxyTab = (
    <div className="flex w-full flex-col gap-6">
      <div className="bg-linear-to-r from-success/15 to-success/5 p-6 rounded-lg border border-success/15">
        <div className="flex items-center gap-3 mb-3">
          <Zap className="text-success" size={24} />
          <h4 className="mb-0 text-base font-semibold text-success">{t("mcpServers.connect.litellmTab.title")}</h4>
        </div>
        <span className="text-success">{t("mcpServers.connect.litellmTab.description")}</span>
      </div>

      <div className="flex w-full flex-col gap-6">
        <FeatureCard
          icon={<KeyIcon className="text-success" size={16} />}
          titleKey="mcpServers.connect.litellmTab.virtualKeyCard.title"
          description={t("mcpServers.connect.litellmTab.virtualKeyCard.description")}
        >
          <div className="flex w-full flex-col gap-4">
            <div>
              <span>{t("mcpServers.connect.litellmTab.virtualKeyCard.instructions")}</span>
            </div>
            <CodeBlock
              title={t("mcpServers.connect.codeBlocks.environmentVariable")}
              code={'export LITELLM_MCP_KEY="<LITELLM_VIRTUAL_KEY>"'}
            />
          </div>
        </FeatureCard>

        <FeatureCard
          icon={<ServerIcon className="text-success" size={16} />}
          titleKey="mcpServers.connect.serverInfoCard.title"
          description={t("mcpServers.connect.serverInfoCard.description")}
        >
          <CodeBlock title={t("mcpServers.connect.codeBlocks.serverUrl")} code={`${endpoint}`} />
        </FeatureCard>

        <FeatureCard
          icon={<Code className="text-success" size={16} />}
          titleKey="mcpServers.connect.implementationExampleCard.title"
          description={t("mcpServers.connect.litellmTab.exampleDescription")}
          serverName={codeSamples.mcpServers.exampleServerId}
          accessGroups={["dev-group"]}
        >
          {(serverHeader) => (
            <CodeBlock
              code={`curl --location '${gatewayBaseUrl}/v1/responses' \\
--header 'Content-Type: application/json' \\
--header "Authorization: Bearer $LITELLM_MCP_KEY" \\
--data '{
    "model": "gpt-4",
    "tools": [
        {
            "type": "mcp",
            "server_label": "litellm",
            "server_url": ${JSON.stringify(proxyToolUrl).replaceAll("'", "\\u0027")},
            "require_approval": "never",
            "headers": {
                "x-litellm-api-key": "Bearer '"$LITELLM_MCP_KEY"'"${serverHeader}
            }
        }
    ],
    "input": "Run available tools",
    "tool_choice": "required"
}'`}
              className="text-xs"
            />
          )}
        </FeatureCard>
      </div>
    </div>
  );

  const openAITab = (
    <div className="flex w-full flex-col gap-6">
      <div className="bg-linear-to-r from-info/15 to-info/5 p-6 rounded-lg border border-info/15">
        <div className="flex items-center gap-3 mb-3">
          <Code className="text-info" size={24} />
          <h4 className="mb-0 text-base font-semibold text-info">{t("mcpServers.connect.openaiTab.title")}</h4>
        </div>
        <span className="text-info">{t("mcpServers.connect.openaiTab.description")}</span>
      </div>

      <div className="flex w-full flex-col gap-6">
        <FeatureCard
          icon={<KeyIcon className="text-info" size={16} />}
          titleKey="mcpServers.connect.openaiTab.apiKeyCard.title"
          description={t("mcpServers.connect.openaiTab.apiKeyCard.description")}
        >
          <div className="flex w-full flex-col gap-4">
            <div>
              <span>
                <Trans
                  i18nKey="mcpServers.connect.openaiTab.apiKeyCard.instructions"
                  components={{
                    docs: (
                      <a
                        href="https://platform.openai.com/api-keys"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-info hover:text-info/80 inline-flex items-center gap-1"
                      />
                    ),
                    icon: <ExternalLinkIcon size={12} />,
                  }}
                />
              </span>
            </div>
            <CodeBlock
              title={t("mcpServers.connect.codeBlocks.environmentVariable")}
              code={'export OPENAI_API_KEY="<OPENAI_API_KEY>"\nexport LITELLM_MCP_KEY="<LITELLM_VIRTUAL_KEY>"'}
            />
          </div>
        </FeatureCard>

        <FeatureCard
          icon={<ServerIcon className="text-info" size={16} />}
          titleKey="mcpServers.connect.serverInfoCard.title"
          description={t("mcpServers.connect.serverInfoCard.description")}
        >
          <CodeBlock title={t("mcpServers.connect.codeBlocks.serverUrl")} code={`${endpoint}`} />
        </FeatureCard>

        <FeatureCard
          icon={<Code className="text-info" size={16} />}
          titleKey="mcpServers.connect.implementationExampleCard.title"
          description={t("mcpServers.connect.openaiTab.exampleDescription")}
          serverName={codeSamples.mcpServers.exampleServerName}
          accessGroups={["dev-group"]}
        >
          {(serverHeader) => (
            <CodeBlock
              code={`curl --location 'https://api.openai.com/v1/responses' \\
--header 'Content-Type: application/json' \\
--header "Authorization: Bearer $OPENAI_API_KEY" \\
--data '{
    "model": "gpt-4.1",
    "tools": [
        {
            "type": "mcp",
            "server_label": "litellm",
            "server_url": "${endpoint}",
            "require_approval": "never",
            "headers": {
                "x-litellm-api-key": "Bearer '"$LITELLM_MCP_KEY"'"${serverHeader}
            }
        }
    ],
    "input": "Run available tools",
    "tool_choice": "required"
}'`}
              className="text-xs"
            />
          )}
        </FeatureCard>
      </div>
    </div>
  );

  const cursorTab = (
    <div className="flex w-full flex-col gap-6">
      <div className="bg-linear-to-r from-purple-50 to-blue-50 p-6 rounded-lg border border-purple-100 dark:from-purple-950 dark:to-blue-950 dark:border-purple-900">
        <div className="flex items-center gap-3 mb-3">
          <Terminal className="text-purple-600 dark:text-purple-400" size={24} />
          <h4 className="mb-0 text-base font-semibold text-purple-900 dark:text-purple-100">
            {t("mcpServers.connect.cursorTab.title")}
          </h4>
        </div>
        <span className="text-purple-700 dark:text-purple-300">
          {term(t("mcpServers.connect.cursorTab.description"))}
        </span>
      </div>

      <Card>
        <CardContent>
          <h5 className="mb-4 text-base font-semibold text-foreground">
            {t("mcpServers.connect.cursorTab.setupTitle")}
          </h5>
          <div className="flex w-full flex-col gap-6">
            <StepCard step={1} title={t("mcpServers.connect.cursorTab.steps.openSettings.title")}>
              <span className="text-muted-foreground">
                <Trans i18nKey="mcpServers.connect.cursorTab.steps.openSettings.body" components={{ kbd: <Kbd /> }} />
              </span>
            </StepCard>

            <StepCard step={2} title={t("mcpServers.connect.cursorTab.steps.navigate.title")}>
              <span className="text-muted-foreground">{t("mcpServers.connect.cursorTab.steps.navigate.body")}</span>
            </StepCard>

            <StepCard step={3} title={t("mcpServers.connect.cursorTab.steps.addConfiguration.title")}>
              <span className="mb-3 text-muted-foreground">
                <Trans
                  i18nKey="mcpServers.connect.cursorTab.steps.addConfiguration.body"
                  components={{ kbd: <Kbd /> }}
                />
              </span>
              <FeatureCard
                icon={<Code className="text-purple-600 dark:text-purple-400" size={16} />}
                titleKey="mcpServers.connect.cursorTab.configurationCard.title"
                description={t("mcpServers.connect.cursorTab.configurationCard.description")}
                serverName={codeSamples.mcpServers.exampleServerName}
                accessGroups={["dev-group"]}
              >
                {(serverHeader) => (
                  <CodeBlock
                    code={`{
    "mcpServers": {
      "${codeSamples.mcpServers.exampleServerId}": {
        "url": "${endpoint}",
        "headers": {
          "x-litellm-api-key": "Bearer \${env:LITELLM_MCP_KEY}"${serverHeader}
        }
      }
    }
  }`}
                    className="text-xs"
                  />
                )}
              </FeatureCard>
            </StepCard>
          </div>
        </CardContent>
      </Card>
    </div>
  );

  return (
    <div className="flex w-full flex-col gap-4">
      <div>
        <h2 className="text-lg font-semibold">{t("mcpServers.connect.title")}</h2>
      </div>
      <Tabs value={apiClient ? connectClient : "http"} onValueChange={changeClient} className="gap-4">
        <TabsList className="h-auto max-w-full flex-wrap justify-start">
          <TabsTrigger value="http">{productNames.streamableHttp}</TabsTrigger>
          <TabsTrigger value="litellm">{productNames.liteLLMProxy}</TabsTrigger>
          <TabsTrigger value="openai">{productNames.openAIApi}</TabsTrigger>
        </TabsList>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          {!apiClient && (
            <div className="flex flex-wrap items-center gap-2">
              <Label htmlFor="mcp-connect-client">{t("mcpServers.agentSetup.clientLabel")}</Label>
              <Select
                value={httpClient}
                onValueChange={(value) => value && changeClient(value)}
                items={[
                  { value: "http", label: t("mcpServers.agentSetup.anyClient") },
                  ...AGENT_IDS.map((id) => ({ value: id, label: AGENTS[id] })),
                ]}
              >
                <SelectTrigger id="mcp-connect-client">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="http">{t("mcpServers.agentSetup.anyClient")}</SelectItem>
                  {AGENT_IDS.map((id) => (
                    <SelectItem key={id} value={id}>
                      {AGENTS[id]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
          {(toolsets.length > 0 || toolset) && (
            <div className="flex flex-wrap items-center gap-2">
              <Label className="text-muted-foreground" htmlFor="mcp-connect-endpoint">
                {t("mcpServers.agentSetup.scope")}
              </Label>
              <Select
                items={[
                  { value: "", label: t("mcpServers.agentSetup.allAvailable") },
                  ...toolsets.map((s) => ({ value: s.toolset_name, label: s.toolset_name })),
                ]}
                value={toolset ?? ""}
                onValueChange={(value) => void setToolset(value || null)}
              >
                <SelectTrigger id="mcp-connect-endpoint">
                  <SelectValue>{toolset || t("mcpServers.agentSetup.allAvailable")}</SelectValue>
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="">{t("mcpServers.agentSetup.allAvailable")}</SelectItem>
                  {toolsets.map((s) => (
                    <SelectItem key={s.toolset_name} value={s.toolset_name}>
                      {s.toolset_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
        </div>
        <TabsContent value="http" keepMounted>
          <div className="max-w-3xl space-y-4">
            {httpClient === "http" ? (
              <>
                <CodeBlock title={t("mcpServers.connect.codeBlocks.serverUrl")} code={endpoint} />
                <div className="grid gap-3 sm:grid-cols-[1fr_2fr]">
                  <CodeBlock title={t("keyValueInput.headerName")} code={codeSamples.mcpServers.upstreamTokenHeader} />
                  <CodeBlock title={t("keyValueInput.headerValue")} code="Bearer <LITELLM_VIRTUAL_KEY>" />
                </div>
              </>
            ) : (
              <>
                <p>{t(`mcpServers.agentSetup.${httpClient}`)}</p>
                <CodeBlock code={agentConfiguration(httpClient, endpoint)} />
              </>
            )}
            <p className="text-sm text-muted-foreground">
              <Trans
                i18nKey={httpClient === "http" ? "mcpServers.agentSetup.httpKey" : "mcpServers.agentSetup.clientKey"}
                components={{
                  keys: <a href={uiHref("api-keys/")} className="text-foreground underline underline-offset-2" />,
                  code: <code />,
                }}
              />
            </p>
            <div className="space-y-2">
              <Button variant="outline" size="sm" onClick={() => void copyPrompt(httpClient)}>
                {copiedPrompt ? <CheckIcon /> : <CopyIcon />}
                {t(copiedPrompt ? "mcpServers.agentSetup.copied" : "mcpServers.agentSetup.copy")}
              </Button>
              <details ref={promptDetails}>
                <summary className="w-fit cursor-pointer text-sm text-muted-foreground">
                  {t("mcpServers.agentSetup.viewPrompt")}
                </summary>
                <Textarea
                  ref={promptField}
                  aria-label={t("mcpServers.agentSetup.viewPrompt")}
                  readOnly
                  className="mt-2 h-36 resize-y field-sizing-fixed"
                  value={typeof window !== "undefined" ? promptFor(httpClient) : ""}
                />
              </details>
            </div>
          </div>
          {httpClient === "cursor" && (
            <details className="mt-4 max-w-3xl">
              <summary className="cursor-pointer text-sm font-medium">{t("mcpServers.agentSetup.advanced")}</summary>
              {cursorTab}
            </details>
          )}
          <a
            href="https://modelcontextprotocol.io/docs/concepts/transports"
            target="_blank"
            rel="noopener noreferrer"
            className="mt-3 inline-block text-xs text-muted-foreground underline"
          >
            {t("mcpServers.connect.httpTab.learnMore")}
          </a>
        </TabsContent>
        <TabsContent value="litellm" keepMounted>
          {liteLLMProxyTab}
        </TabsContent>
        <TabsContent value="openai" keepMounted>
          {openAITab}
        </TabsContent>
      </Tabs>
    </div>
  );
};
export default MCPConnect;
