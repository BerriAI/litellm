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
import {
  CopyIcon,
  Globe,
  Zap,
  Terminal,
  Code,
  CheckIcon,
  ExternalLinkIcon,
  Info,
  KeyIcon,
  ServerIcon,
} from "lucide-react";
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
const AGENT_IDS = ["codex", "desktop", "claude", "cursor"] as const;

const CLIENT_GROUPS = {
  codex: "agents",
  desktop: "agents",
  claude: "agents",
  cursor: "agents",
  openai: "api",
  litellm: "api",
  http: "manual",
} as const;
const GROUPS = ["agents", "api", "manual"] as const;
const GROUP_DEFAULTS = { agents: "codex", api: "openai", manual: "http" } as const;

interface CodeBlockProps {
  code: string;
  title?: string;
  copyKey: string;
  className?: string;
}

interface FeatureCardProps {
  icon: React.ReactNode;
  titleKey: ParseKeys;
  description: string;
  children: React.ReactNode;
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

  const getHeadersConfig = () => {
    const headers: Record<string, any> = {
      "x-litellm-api-key": "Bearer YOUR_LITELLM_API_KEY",
    };
    if (useServerHeader && serverName) {
      const formattedServerName = serverName.replace(/\s+/g, "_");
      // Include both server name and access groups in the same header (comma-separated string)
      const serverAndGroups = [formattedServerName, ...accessGroups].join(",");
      headers["x-mcp-servers"] = serverAndGroups;
    }
    return headers;
  };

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
        {serverName &&
          (titleKey === "mcpServers.connect.implementationExampleCard.title" ||
            titleKey === "mcpServers.connect.cursorTab.configurationCard.title") && (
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
        {React.Children.map(children, (child) => {
          if (
            React.isValidElement<CodeBlockProps>(child) &&
            child.props.hasOwnProperty("code") &&
            child.props.hasOwnProperty("copyKey")
          ) {
            const code = child.props.code;
            if (code && code.includes('"headers":')) {
              return React.cloneElement(child, {
                code: code.replace(/"headers":\s*{[^}]*}/, `"headers": ${JSON.stringify(getHeadersConfig(), null, 8)}`),
              });
            }
          }
          return child;
        })}
      </CardContent>
    </Card>
  );
};

const CodeBlock: React.FC<CodeBlockProps> = ({ code, title, className = "" }) => {
  const [copied, setCopied] = useState(false);

  const copyCode = async () => {
    if (!(await utilCopyToClipboard(code))) return;
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="relative group">
      {title && (
        <div className="flex items-center gap-2 mb-2">
          <Code size={16} className="text-info" />
          <strong className="font-semibold text-foreground">{title}</strong>
        </div>
      )}
      <Card className={`relative bg-muted ${className}`}>
        <CardContent>
          <Button
            variant="ghost"
            size="icon-xs"
            onClick={copyCode}
            className={`absolute top-2 right-2 z-raised transition-all duration-200 ${
              copied
                ? "text-success bg-success/10 border-success/20"
                : "text-muted-foreground hover:text-foreground hover:bg-accent"
            }`}
          >
            {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
          </Button>
          <pre className="text-sm overflow-x-auto pr-10 text-foreground font-mono leading-relaxed">{code}</pre>
        </CardContent>
      </Card>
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

interface MCPConnectProps {
  toolsets?: readonly { toolset_name: string }[];
  accessToken: string | null;
  currentServerAccessGroups?: string[];
}

const MCPConnect: React.FC<MCPConnectProps> = ({ accessToken, currentServerAccessGroups = [], toolsets = [] }) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const docBaseUrl = useProxySettings(accessToken).LITELLM_UI_API_DOC_BASE_URL;
  const proxyBaseUrl = resolveSnippetBaseUrl(docBaseUrl, getProxyBaseUrl());
  const gatewayBaseUrl = resolveSnippetBaseUrl(docBaseUrl, getGatewayBaseUrl());
  const [currentServer] = useState("Zapier_MCP"); // This should match the current server being viewed
  const [connectClient, setConnectClient] = useUrlTab(CONNECT_CLIENTS, "codex", "connect_client");

  const group = CLIENT_GROUPS[connectClient];
  const [toolset, setToolset] = useQueryState("toolset", parseAsString);
  const base =
    (toolset ? gatewayBaseUrl : proxyBaseUrl) || (typeof window === "undefined" ? "" : window.location.origin);
  const endpoint = base.replace(/\/+$/, "") + (toolset ? "/toolset/" + encodeURIComponent(toolset) : "") + "/mcp";
  const [useVirtualKey, setUseVirtualKey] = useState(true);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const changeClient = (client: (typeof CONNECT_CLIENTS)[number]) => {
    setCopiedPrompt(false);
    setConnectClient(client);
  };
  const promptFor = (agent: AgentClient) => {
    const absolute = (path: string) => new URL(uiHref(path), window.location.origin).href;
    return buildAgentSetupPrompt(
      agent,
      endpoint,
      { connections: absolute("connect/"), catalog: absolute("mcp-servers/") + "?preset=" },
      useVirtualKey,
    );
  };
  const copyPrompt = async (agent: AgentClient) => {
    const prompt = promptFor(agent);
    if (!(await utilCopyToClipboard(prompt))) {
      const field = document.getElementById("setup-prompt-" + agent) as HTMLTextAreaElement | null;
      field?.focus();
      field?.select();
      return;
    }
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 2000);
  };
  const agentGuide = (agent: AgentClient) => (
    <div className="grid max-w-6xl items-start gap-5 lg:grid-cols-2">
      <section className="min-w-0 space-y-3 rounded-lg border bg-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold">{t("mcpServers.agentSetup.withPrompt")}</h3>
          <Button size="sm" onClick={() => void copyPrompt(agent)}>
            <CopyIcon />
            {t(copiedPrompt ? "mcpServers.agentSetup.copied" : "mcpServers.agentSetup.copy")}
          </Button>
        </div>
        <Label className="block text-sm text-muted-foreground" htmlFor={`setup-prompt-${agent}`}>
          {t("mcpServers.agentSetup.paste", { client: AGENTS[agent] })}
        </Label>
        <Textarea
          id={`setup-prompt-${agent}`}
          readOnly
          className="h-48 resize-y field-sizing-fixed bg-muted/30 leading-relaxed"
          value={typeof window !== "undefined" ? promptFor(agent) : ""}
        />
      </section>
      <section className="min-w-0 space-y-3 px-1 py-4">
        <h3 className="text-base font-semibold">{t("mcpServers.agentSetup.manual")}</h3>
        <p className="text-sm">
          {t(
            useVirtualKey && agent === "claude" ? "mcpServers.agentSetup.claudeKey" : `mcpServers.agentSetup.${agent}`,
          )}
        </p>
        <CodeBlock copyKey={agent} code={agentConfiguration(agent, endpoint, useVirtualKey)} />
        <div className="flex flex-wrap items-center gap-2">
          <Switch
            id={`virtual-key-${agent}`}
            checked={useVirtualKey}
            onCheckedChange={(checked) => {
              setUseVirtualKey(checked);
              setCopiedPrompt(false);
            }}
          />
          <Label htmlFor={`virtual-key-${agent}`}>{t("mcpServers.agentSetup.useKey")}</Label>
        </div>
        <p className="text-sm text-muted-foreground">
          {useVirtualKey ? (
            <>
              {t("mcpServers.agentSetup.keyInstructions")}{" "}
              <a href={uiHref("api-keys/")} className="underline">
                {t("shell.nav.items.virtualKeys")}
              </a>
            </>
          ) : (
            t("mcpServers.agentSetup.browserAuth")
          )}
        </p>
        <p className="text-sm text-muted-foreground">{t("mcpServers.agentSetup.verify")}</p>
      </section>
    </div>
  );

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
              code='export LITELLM_API_KEY="sk-..."'
              copyKey="litellm-env"
            />
          </div>
        </FeatureCard>

        <FeatureCard
          icon={<ServerIcon className="text-success" size={16} />}
          titleKey="mcpServers.connect.serverInfoCard.title"
          description={t("mcpServers.connect.serverInfoCard.description")}
        >
          <CodeBlock
            title={t("mcpServers.connect.codeBlocks.serverUrl")}
            code={`${endpoint}`}
            copyKey="litellm-server-url"
          />
        </FeatureCard>

        <FeatureCard
          icon={<Code className="text-success" size={16} />}
          titleKey="mcpServers.connect.implementationExampleCard.title"
          description={t("mcpServers.connect.litellmTab.exampleDescription")}
          serverName={currentServer}
          accessGroups={["dev-group"]}
        >
          <CodeBlock
            code={`curl --location '${gatewayBaseUrl}/v1/responses' \\
--header 'Content-Type: application/json' \\
--header "Authorization: Bearer $LITELLM_VIRTUAL_KEY" \\
--data '{
    "model": "gpt-4",
    "tools": [
        {
            "type": "mcp",
            "server_label": "litellm",
            "server_url": "${toolset ? endpoint : "litellm_proxy"}",
            "require_approval": "never",
            "headers": {
                "x-litellm-api-key": "Bearer YOUR_LITELLM_VIRTUAL_KEY",
                "x-mcp-servers": "Zapier_MCP,dev-group"
            }
        }
    ],
    "input": "Run available tools",
    "tool_choice": "required"
}'`}
            copyKey="litellm-curl"
            className="text-xs"
          />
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
              code='export OPENAI_API_KEY="sk-..."'
              copyKey="openai-env"
            />
          </div>
        </FeatureCard>

        <FeatureCard
          icon={<ServerIcon className="text-info" size={16} />}
          titleKey="mcpServers.connect.serverInfoCard.title"
          description={t("mcpServers.connect.serverInfoCard.description")}
        >
          <CodeBlock
            title={t("mcpServers.connect.codeBlocks.serverUrl")}
            code={`${endpoint}`}
            copyKey="openai-server-url"
          />
        </FeatureCard>

        <FeatureCard
          icon={<Code className="text-info" size={16} />}
          titleKey="mcpServers.connect.implementationExampleCard.title"
          description={t("mcpServers.connect.openaiTab.exampleDescription")}
          serverName={codeSamples.mcpServers.exampleServerName}
          accessGroups={["dev-group"]}
        >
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
                "x-litellm-api-key": "Bearer YOUR_LITELLM_API_KEY",
                "x-mcp-servers": "Zapier_MCP,dev-group"
            }
        }
    ],
    "input": "Run available tools",
    "tool_choice": "required"
}'`}
            copyKey="openai-curl"
            className="text-xs"
          />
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
                <CodeBlock
                  code={`{
    "mcpServers": {
      "Zapier_MCP": {
        "url": "${endpoint}",
        "headers": {
          "x-litellm-api-key": "Bearer YOUR_LITELLM_API_KEY",
          "x-mcp-servers": "Zapier_MCP,dev-group"
        }
      }
    }
  }`}
                  copyKey="cursor-config"
                  className="text-xs"
                />
              </FeatureCard>
            </StepCard>
          </div>
        </CardContent>
      </Card>
    </div>
  );

  const streamableHTTPTab = (
    <div className="flex w-full flex-col gap-6">
      <div className="bg-linear-to-r from-success/15 to-success/5 p-6 rounded-lg border border-success/15">
        <div className="flex items-center gap-3 mb-3">
          <Globe className="text-success" size={24} />
          <h4 className="mb-0 text-base font-semibold text-success">{t("mcpServers.connect.httpTab.title")}</h4>
        </div>
        <span className="text-success">{t("mcpServers.connect.httpTab.description")}</span>
      </div>

      <FeatureCard
        icon={<Globe className="text-success" size={16} />}
        titleKey="mcpServers.connect.httpTab.connectionCard.title"
        description={t("mcpServers.connect.httpTab.connectionCard.description")}
      >
        <div className="flex w-full flex-col gap-4">
          <div>
            <span>{t("mcpServers.connect.httpTab.connectionCard.instructions")}</span>
          </div>
          <CodeBlock
            title={t("mcpServers.connect.codeBlocks.serverUrl")}
            code={`${endpoint}`}
            copyKey="http-server-url"
          />
          <CodeBlock
            title={t("mcpServers.connect.codeBlocks.headersConfiguration")}
            code={JSON.stringify(
              {
                "x-litellm-api-key": "Bearer YOUR_LITELLM_API_KEY",
              },
              null,
              2,
            )}
            copyKey="http-headers"
          />
          <div className="mt-4">
            <Button
              variant="link"
              className="p-0 h-auto text-info hover:text-info/80"
              nativeButton={false}
              render={
                <a
                  href="https://modelcontextprotocol.io/docs/concepts/transports"
                  target="_blank"
                  rel="noopener noreferrer"
                />
              }
            >
              <ExternalLinkIcon size={14} />
              {t("mcpServers.connect.httpTab.learnMore")}
            </Button>
          </div>
        </div>
      </FeatureCard>
    </div>
  );

  return (
    <div className="flex w-full flex-col gap-4">
      <div>
        <h2 className="text-lg font-semibold">{t("mcpServers.connect.title")}</h2>
        <p className="text-sm text-muted-foreground">{t("mcpServers.agentSetup.endpoint")}</p>
      </div>
      <div className="max-w-3xl">
        <Label className="mb-1" htmlFor="mcp-connect-endpoint">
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
      <div className="max-w-3xl">
        <CodeBlock code={endpoint} copyKey="endpoint" />
      </div>
      <div className="flex flex-wrap gap-2 border-b pb-2" role="group" aria-label={t("mcpServers.connect.title")}>
        {GROUPS.map((key) => (
          <Button
            key={key}
            size="sm"
            variant={group === key ? "secondary" : "ghost"}
            aria-pressed={key === group}
            onClick={() => changeClient(GROUP_DEFAULTS[key])}
          >
            {t(`mcpServers.agentSetup.${key}`)}
          </Button>
        ))}
      </div>
      <Tabs value={connectClient} onValueChange={changeClient} className="gap-4">
        <TabsList className="h-auto max-w-full flex-wrap justify-start gap-1">
          {group === "agents" &&
            AGENT_IDS.map((id) => (
              <TabsTrigger key={id} value={id}>
                {AGENTS[id]}
              </TabsTrigger>
            ))}
          {group === "api" && (
            <>
              <TabsTrigger value="litellm">{productNames.liteLLMProxy}</TabsTrigger>
              <TabsTrigger value="openai">{productNames.openAIApi}</TabsTrigger>
            </>
          )}
          {group === "manual" && <TabsTrigger value="http">{productNames.streamableHttp}</TabsTrigger>}
        </TabsList>
        {AGENT_IDS.map((id) => (
          <TabsContent key={id} value={id} keepMounted>
            {agentGuide(id)}
            {id === "cursor" && (
              <details className="mt-4">
                <summary className="cursor-pointer text-sm font-medium">{t("mcpServers.agentSetup.advanced")}</summary>
                {cursorTab}
              </details>
            )}
          </TabsContent>
        ))}
        <TabsContent value="http" keepMounted>
          {streamableHTTPTab}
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
