"use client";

import { useChat, type UseChatOptions } from "@ai-sdk/react";
import { DefaultChatTransport, type UIMessage } from "ai";
import {
  ArrowLeft,
  ArrowUp,
  Bot,
  ChevronDown,
  Cpu,
  LayoutGrid,
  Menu,
  MessageSquare,
  Plus,
  Sparkles,
} from "lucide-react";
import { parseAsString, useQueryState } from "nuqs";
import { useRouter } from "next/navigation";
import { Suspense, useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import type { StickToBottomContext } from "use-stick-to-bottom";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import {
  Conversation,
  ConversationContent,
  ConversationEmptyState,
  ConversationScrollButton,
} from "@/components/ai-elements/conversation";
import { Message, MessageContent, MessageResponse } from "@/components/ai-elements/message";
import {
  PromptInput,
  PromptInputFooter,
  PromptInputSubmit,
  PromptInputTextarea,
  PromptInputTools,
} from "@/components/ai-elements/prompt-input";
import { Logo } from "@/components/molecules/logo/Logo";
import { getGatewayBaseUrl, getGlobalLitellmHeaderName } from "@/components/networking";
import { getProviderLogoAndName } from "@/components/provider_info_helpers";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, createApiClient, type HttpMethod } from "@/lib/http/client";
import { uiHref } from "@/utils/uiHref";
import "./chat-glass.css";
import { segmentParts } from "./toolActivity";
import { ToolActivity, type MCPServerChoice } from "./ToolCalls";
import { ToolsPicker, useConversationMcpOAuth } from "./ToolsPicker";

type Summary = { id: string; title: string; default_model: string | null; a2a_agent_id: string | null };
type Conversation = Summary & { messages: UIMessage[] };
type Choice = { id: string; name: string };
type ModelChoice = Choice & { provider?: string };
type Catalog = { models: ModelChoice[]; agents: Choice[]; mcpServers: MCPServerChoice[] };
type LoadState = { items: Summary[]; next_cursor: string | null };

const prefix = "/v1/litellm-chat";
const chatApiClient = createApiClient({
  getBaseUrl: getGatewayBaseUrl,
  getAuthHeaderName: getGlobalLitellmHeaderName,
});

function conversationPath(id: string) {
  return `${prefix}/conversations/${encodeURIComponent(id)}`;
}

function modelProvider(id: string) {
  if (id.startsWith("gpt-")) return "openai";
  if (id.startsWith("claude-")) return "anthropic";
  const provider = id.includes("/") ? id.split("/")[0] : id;
  return getProviderLogoAndName(provider).logo ? provider : undefined;
}

function ModelIcon({ provider }: { provider?: string }) {
  return provider ? <Logo provider={provider} className="size-4 shrink-0 object-contain" /> : <Cpu size={16} />;
}

function useGateway(accessToken: string | null) {
  return useMemo(() => {
    const base = getGatewayBaseUrl();
    const headers = { [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}` };
    return {
      transport: new DefaultChatTransport<UIMessage>({ api: `${base}${prefix}/vercel-ai/chat`, headers }),
      request<T>(path: string, method: HttpMethod = "GET", body?: object): Promise<T> {
        return chatApiClient.request<T>(method, path, { accessToken, body });
      },
    };
  }, [accessToken]);
}

function BackendPicker({
  label,
  value,
  models,
  agents = [],
  onChange,
  disabled,
}: {
  label: string;
  value: string;
  models: ModelChoice[];
  agents?: Choice[];
  onChange: (value: string) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation();
  const selectedModel = models.find((item) => item.id === value);
  const selectedAgent = agents.find((item) => item.id === value);

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        className="chat-picker-trigger"
        aria-label={label}
        disabled={disabled || (!models.length && !agents.length)}
      >
        {selectedAgent ? <Bot size={16} /> : <ModelIcon provider={selectedModel?.provider} />}
        <span className="truncate">
          {selectedAgent?.name ?? selectedModel?.name ?? (value || t("conversationChat.noBackends"))}
        </span>
        <ChevronDown size={14} />
      </DropdownMenuTrigger>
      <DropdownMenuContent className="chat-picker-popup" side="top">
        <DropdownMenuRadioGroup value={value} onValueChange={onChange}>
          {!!models.length && (
            <DropdownMenuGroup>
              <DropdownMenuLabel>{t("conversationChat.models")}</DropdownMenuLabel>
              {models.map((item) => (
                <DropdownMenuRadioItem value={item.id} key={item.id} closeOnClick>
                  <ModelIcon provider={item.provider} /> {item.name}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuGroup>
          )}
          {!!agents.length && (
            <DropdownMenuGroup>
              <DropdownMenuLabel>{t("conversationChat.agents")}</DropdownMenuLabel>
              {agents.map((item) => (
                <DropdownMenuRadioItem value={item.id} key={item.id} closeOnClick>
                  <Bot /> {item.name}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuGroup>
          )}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function Thread({
  conversation,
  catalog,
  transport,
  takeFirstPrompt,
  refreshTitle,
  initialTools,
  accessToken,
  disconnectingIds,
  onConnected,
  onDisconnect,
}: {
  conversation: Conversation;
  catalog: Catalog;
  transport: DefaultChatTransport<UIMessage>;
  takeFirstPrompt: (conversationId: string) => string | undefined;
  refreshTitle: (conversationId: string) => void;
  initialTools: string[];
  accessToken: string | null;
  disconnectingIds: ReadonlySet<string>;
  onConnected: () => void;
  onDisconnect: (serverId: string) => void;
}) {
  const { t } = useTranslation();
  const [model, setModel] = useState(conversation.default_model ?? "");
  const [draft, setDraft] = useState("");
  const [tools, setTools] = useState(initialTools);
  const activeTools = useMemo(() => {
    const unavailable = new Set(
      catalog.mcpServers
        .filter((server) => server.requires_user_oauth && !server.oauth_connected)
        .map((server) => server.id),
    );
    return unavailable.size ? tools.filter((serverId) => !unavailable.has(serverId)) : tools;
  }, [catalog.mcpServers, tools]);
  const chatOptions: UseChatOptions<UIMessage> = {
    id: conversation.id,
    messages: conversation.messages,
    transport,
    onFinish: ({ messages }) => {
      if (messages.filter(({ role }) => role === "user").length === 1) refreshTitle(conversation.id);
    },
  };
  const { messages, sendMessage, stop, status, error } = useChat(chatOptions);
  const conversationRef = useRef<StickToBottomContext>(null);
  const busy = status === "submitted" || status === "streaming";
  const boundAgent = catalog.agents.find((agent) => agent.id === conversation.a2a_agent_id);
  const readOnly = !!conversation.a2a_agent_id && !boundAgent;
  const hasBackend = !!conversation.a2a_agent_id || !!model;
  const canSend = !readOnly && hasBackend && !!draft.trim();

  useEffect(() => {
    if (readOnly || !hasBackend) return;
    const text = takeFirstPrompt(conversation.id);
    if (text) {
      void sendMessage(
        { text },
        conversation.a2a_agent_id
          ? undefined
          : { body: { model, ...(activeTools.length && { mcp_server_ids: activeTools }) } },
      );
    }
  }, [
    conversation.id,
    conversation.a2a_agent_id,
    hasBackend,
    model,
    readOnly,
    sendMessage,
    takeFirstPrompt,
    activeTools,
  ]);

  function send() {
    if (busy || !canSend) return;
    void sendMessage(
      { text: draft },
      conversation.a2a_agent_id
        ? undefined
        : { body: { model, ...(activeTools.length && { mcp_server_ids: activeTools }) } },
    );
    setDraft("");
    void conversationRef.current?.scrollToBottom();
  }

  return (
    <>
      <Conversation
        className="min-h-0"
        initial="instant"
        aria-label={t("conversationChat.messages")}
        contextRef={conversationRef}
      >
        <ConversationContent className="chat-measure mx-auto gap-5 px-4 py-6">
          {messages.length === 0 && (
            <ConversationEmptyState className="p-0" description={t("conversationChat.emptyThread")} />
          )}
          {messages.map((message, messageIndex) => (
            <Message
              key={message.id}
              from={message.role}
              className={message.role === "user" ? "max-w-[85%]" : "flex-row gap-3 py-2"}
            >
              <span className="sr-only">
                {message.role === "user" ? t("conversationChat.you") : t("conversationChat.assistant")}
              </span>
              {message.role === "assistant" && <Sparkles aria-hidden className="chat-mark size-8 shrink-0" />}
              <MessageContent className={message.role === "user" ? "chat-user-message" : undefined}>
                {segmentParts(message.parts).map((segment) =>
                  segment.kind === "text" ? (
                    <MessageResponse key={segment.key}>{segment.text}</MessageResponse>
                  ) : (
                    <ToolActivity
                      key={segment.key}
                      tools={segment.tools}
                      servers={catalog.mcpServers}
                      running={busy && messageIndex === messages.length - 1}
                    />
                  ),
                )}
              </MessageContent>
            </Message>
          ))}
        </ConversationContent>
        <ConversationScrollButton
          className="chat-scroll-bottom"
          variant="ghost"
          aria-label={t("conversationChat.scrollToBottom")}
        />
      </Conversation>
      <div className="chat-measure mx-auto w-full space-y-2 px-4 pb-6 pt-2">
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error.message}
          </p>
        )}
        {readOnly && <p className="text-sm text-muted-foreground">{t("conversationChat.readOnly")}</p>}
        <PromptInput className="chat-composer" onSubmit={send}>
          <PromptInputTextarea
            aria-label={t("conversationChat.message")}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            disabled={readOnly}
            maxLength={32768}
            placeholder={t("conversationChat.writeMessage")}
            className="chat-editor"
          />
          <PromptInputFooter className="gap-3 px-1 pb-1">
            <PromptInputTools className="min-w-0 flex-wrap gap-2">
              {conversation.a2a_agent_id ? (
                <span className="chat-picker-trigger">
                  <Bot size={16} />
                  <span className="truncate">{boundAgent?.name ?? t("conversationChat.agent")}</span>
                </span>
              ) : (
                <>
                  <BackendPicker
                    label={t("conversationChat.turnModel")}
                    value={model}
                    models={
                      catalog.models.some((item) => item.id === model)
                        ? catalog.models
                        : [{ id: model, name: model }, ...catalog.models]
                    }
                    onChange={setModel}
                    disabled={busy}
                  />
                  <ToolsPicker
                    servers={catalog.mcpServers}
                    selected={activeTools}
                    onChange={setTools}
                    disabled={busy}
                    accessToken={accessToken}
                    disconnectingIds={disconnectingIds}
                    onConnected={onConnected}
                    onDisconnect={onDisconnect}
                  />
                </>
              )}
            </PromptInputTools>
            <PromptInputSubmit
              className="chat-send"
              status={status}
              onStop={() => void stop()}
              aria-label={busy ? t("conversationChat.stop") : t("conversationChat.send")}
              disabled={!busy && !canSend}
            >
              {busy ? undefined : <ArrowUp />}
            </PromptInputSubmit>
          </PromptInputFooter>
        </PromptInput>
      </div>
    </>
  );
}

function chatView(id: string | null, conversation: Conversation | null, catalog: Catalog | null) {
  if (!id) return { kind: "draft" } as const;
  if (id !== conversation?.id || !catalog) return { kind: "loading" } as const;
  return { kind: "thread", conversation, catalog } as const;
}

function markMcpServerDisconnected(catalog: Catalog | null, serverId: string): Catalog | null {
  if (!catalog) return catalog;
  return {
    ...catalog,
    mcpServers: catalog.mcpServers.map((server) =>
      server.id === serverId ? { ...server, oauth_connected: false } : server,
    ),
  };
}

function Conversations() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const gateway = useGateway(accessToken);
  const [id, setId] = useQueryState("conversation", parseAsString.withOptions({ history: "push" }));
  const [page, setPage] = useState<LoadState | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [choice, setChoice] = useState("");
  const [tools, setTools] = useState<string[]>([]);
  const [initialTools, setInitialTools] = useState<{ id: string; servers: string[] } | null>(null);
  const [prompt, setPrompt] = useState("");
  const firstPrompt = useRef<{ conversationId: string; text: string }>(null);
  const [rename, setRename] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const view = chatView(id, conversation, catalog);

  const handleServersUpdated = useCallback((mcpServers: MCPServerChoice[]) => {
    setCatalog((current) => (current ? { ...current, mcpServers } : current));
  }, []);

  const handleServerDisconnected = useCallback((serverId: string) => {
    setTools((current) => current.filter((item) => item !== serverId));
    setCatalog((current) => markMcpServerDisconnected(current, serverId));
  }, []);

  const mcpOAuthOptions = {
    accessToken,
    request: gateway.request,
    prefix,
    onServersUpdated: handleServersUpdated,
    onServerDisconnected: handleServerDisconnected,
    onError: setError,
  };
  const { disconnectingIds, handleOAuthConnected, disconnectServer } = useConversationMcpOAuth(mcpOAuthOptions);

  const takeFirstPrompt = useCallback((conversationId: string) => {
    const pending = firstPrompt.current;
    if (pending?.conversationId !== conversationId) return;
    firstPrompt.current = null;
    return pending.text;
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    void Promise.all([
      gateway.request<LoadState>(`${prefix}/conversations`),
      gateway.request<{ data: { id: string }[] }>("/v1/models"),
      gateway.request<Choice[]>(`${prefix}/a2a-agents`).catch((cause: unknown) => {
        if (cause instanceof ApiError && cause.status === 403) return [];
        throw cause;
      }),
      gateway.request<MCPServerChoice[]>(`${prefix}/mcp-servers`).catch(() => []),
    ])
      .then(([conversations, modelList, agents, mcpServers]) => {
        if (!active) return;
        const models = modelList.data.map(({ id }) => ({ id, name: id, provider: modelProvider(id) }));
        setPage(conversations);
        setCatalog({ models, agents, mcpServers });
        if (models.length) setChoice(`model:${models[0].id}`);
        else setChoice(agents.length ? `agent:${agents[0].id}` : "");
      })
      .catch((cause: Error) => {
        if (active) setError(cause.message);
      });
    return () => {
      active = false;
    };
  }, [accessToken, gateway]);

  useEffect(() => {
    if (!id || !accessToken) return;
    let active = true;
    void gateway
      .request<Conversation>(conversationPath(id))
      .then((value) => {
        if (active) setConversation(value);
      })
      .catch((cause: Error) => {
        if (active) {
          setError(cause.message);
          void setId(null);
        }
      });
    return () => {
      active = false;
    };
  }, [id, accessToken, gateway, setId]);

  async function mutate(action: () => Promise<void>) {
    setSaving(true);
    setError("");
    try {
      await action();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The Gateway request failed.");
    } finally {
      setSaving(false);
    }
  }

  function choose(next: string | null) {
    setShowHistory(false);
    firstPrompt.current = null;
    setRename(null);
    setPrompt("");
    setTools([]);
    setError("");
    void setId(next);
  }

  function create() {
    if (!choice || saving || !prompt.trim()) return;
    const binding = choice.startsWith("agent:")
      ? { a2a_agent_id: choice.slice(6) }
      : { default_model: choice.slice(6) };
    void mutate(async () => {
      const record = await gateway.request<Summary>(`${prefix}/conversations`, "POST", binding);
      setPage((current) => (current ? { ...current, items: [record, ...current.items] } : current));
      firstPrompt.current = { conversationId: record.id, text: prompt };
      setInitialTools({ id: record.id, servers: record.a2a_agent_id ? [] : tools });
      setPrompt("");
      setConversation({ ...record, messages: [] });
      await setId(record.id);
    });
  }

  function saveTitle(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (view.kind !== "thread" || !rename?.trim()) return;
    void mutate(async () => {
      const saved = await gateway.request<Summary>(conversationPath(view.conversation.id), "PATCH", {
        title: rename.trim(),
      });
      updateTitle(saved);
      setRename(null);
    });
  }

  function updateTitle({ id, title }: Summary) {
    setConversation((current) => (current?.id === id ? { ...current, title } : current));
    setPage((current) =>
      current
        ? { ...current, items: current.items.map((item) => (item.id === id ? { ...item, title } : item)) }
        : current,
    );
  }

  function refreshTitle(id: string) {
    void gateway
      .request<Conversation>(conversationPath(id))
      .then(updateTitle)
      .catch((cause: Error) => setError(cause.message));
  }

  return (
    <main className="chat-glass">
      <section className="chat-workspace">
        {showHistory && (
          <button
            type="button"
            aria-label={t("conversationChat.cancel")}
            className="chat-history-scrim"
            onClick={() => setShowHistory(false)}
          />
        )}
        <aside
          aria-label={t("conversationChat.saved")}
          className="chat-history flex flex-col gap-2 overflow-y-auto p-3"
          data-open={showHistory}
        >
          <div className="flex items-center justify-between gap-1">
            <h1 className="flex items-center gap-2 truncate text-sm font-semibold">
              <MessageSquare size={18} />
              {t("shell.viewSwitcher.chat")}
            </h1>
            <Button
              variant="ghost"
              size="icon"
              aria-label={t("conversationChat.new")}
              title={t("conversationChat.new")}
              onClick={() => choose(null)}
            >
              <Plus />
            </Button>
          </div>
          {!page && !error && <Skeleton className="h-8 w-full" />}
          {page?.items.map((item) => (
            <Button
              key={item.id}
              variant="ghost"
              aria-current={id === item.id ? "page" : undefined}
              onClick={() => choose(item.id)}
              className="chat-history-item w-full justify-start overflow-hidden"
            >
              <MessageSquare />
              <span className="truncate">{item.title}</span>
            </Button>
          ))}
          {page?.next_cursor && (
            <Button
              variant="ghost"
              disabled={saving}
              onClick={() =>
                void mutate(async () => {
                  const next = await gateway.request<LoadState>(
                    `${prefix}/conversations?cursor=${encodeURIComponent(page.next_cursor ?? "")}`,
                  );
                  setPage({ items: [...page.items, ...next.items], next_cursor: next.next_cursor });
                })
              }
            >
              {t("conversationChat.loadMore")}
            </Button>
          )}
          <div className="mt-auto flex flex-col gap-1">
            <a className="chat-back" href={uiHref("chat/integrations")}>
              <LayoutGrid size={16} />
              {t("chat.shell.integrations")}
            </a>
            <a className="chat-back" href={uiHref("")}>
              <ArrowLeft size={16} />
              {t("conversationChat.backToDashboard")}
            </a>
          </div>
        </aside>
        <div className="chat-pane flex min-w-0 flex-1 flex-col overflow-hidden">
          <div className="chat-mobile-toolbar">
            <Button
              variant="ghost"
              size="icon"
              aria-expanded={showHistory}
              aria-label={t("conversationChat.saved")}
              onClick={() => setShowHistory(!showHistory)}
            >
              <Menu />
            </Button>
          </div>
          {error && (
            <p role="alert" className="border-b px-4 py-2 text-sm text-destructive">
              {error}
            </p>
          )}
          {view.kind === "thread" && (
            <>
              <header className="chat-thread-header flex items-center justify-between gap-2 px-4 py-2">
                {rename === null ? (
                  <h2 className="truncate font-medium">{view.conversation.title}</h2>
                ) : (
                  <form className="flex min-w-0 gap-2" onSubmit={saveTitle}>
                    <Input
                      aria-label={t("conversationChat.title")}
                      value={rename}
                      maxLength={256}
                      onChange={(event) => setRename(event.target.value)}
                    />
                    <Button size="sm" type="submit" disabled={saving}>
                      {t("conversationChat.save")}
                    </Button>
                    <Button size="sm" variant="ghost" type="button" onClick={() => setRename(null)}>
                      {t("conversationChat.cancel")}
                    </Button>
                  </form>
                )}
                {rename === null && (
                  <div className="flex gap-1">
                    <Button size="sm" variant="ghost" onClick={() => setRename(view.conversation.title)}>
                      {t("conversationChat.rename")}
                    </Button>
                    <AlertDialog>
                      <AlertDialogTrigger
                        render={
                          <Button size="sm" variant="ghost">
                            {t("conversationChat.delete")}
                          </Button>
                        }
                      />
                      <AlertDialogContent>
                        <AlertDialogHeader>
                          <AlertDialogTitle>{t("conversationChat.deleteTitle")}</AlertDialogTitle>
                          <AlertDialogDescription>{t("conversationChat.deleteDescription")}</AlertDialogDescription>
                        </AlertDialogHeader>
                        <AlertDialogFooter>
                          <AlertDialogCancel>{t("conversationChat.cancel")}</AlertDialogCancel>
                          <AlertDialogAction
                            onClick={() =>
                              void mutate(async () => {
                                await gateway.request(conversationPath(view.conversation.id), "DELETE");
                                setPage((current) =>
                                  current
                                    ? {
                                        ...current,
                                        items: current.items.filter((item) => item.id !== view.conversation.id),
                                      }
                                    : current,
                                );
                                choose(null);
                              })
                            }
                          >
                            {t("conversationChat.delete")}
                          </AlertDialogAction>
                        </AlertDialogFooter>
                      </AlertDialogContent>
                    </AlertDialog>
                  </div>
                )}
              </header>
              <Thread
                key={view.conversation.id}
                conversation={view.conversation}
                catalog={view.catalog}
                transport={gateway.transport}
                takeFirstPrompt={takeFirstPrompt}
                refreshTitle={refreshTitle}
                initialTools={initialTools?.id === view.conversation.id ? initialTools.servers : []}
                accessToken={accessToken}
                disconnectingIds={disconnectingIds}
                onConnected={handleOAuthConnected}
                onDisconnect={disconnectServer}
              />
            </>
          )}
          {view.kind === "loading" && <Skeleton className="m-6 h-24" />}
          {view.kind === "draft" && (
            <div className="chat-measure mx-auto my-auto w-full px-4 py-8">
              <div className="chat-welcome">
                <Sparkles aria-hidden className="chat-mark size-14" />
                <h2>{t("conversationChat.welcome")}</h2>
              </div>
              <PromptInput className="chat-composer" onSubmit={create}>
                <PromptInputTextarea
                  aria-label={t("conversationChat.draft")}
                  placeholder={t("conversationChat.draftPlaceholder")}
                  value={prompt}
                  maxLength={32768}
                  onChange={(event) => setPrompt(event.target.value)}
                  className="chat-editor"
                />
                <PromptInputFooter className="gap-3 px-1 pb-1">
                  {catalog ? (
                    <PromptInputTools className="min-w-0 flex-wrap gap-2">
                      <BackendPicker
                        label={t("conversationChat.backend")}
                        value={choice}
                        models={catalog.models.map((item) => ({ ...item, id: `model:${item.id}` }))}
                        agents={catalog.agents.map(({ id, name }) => ({ id: `agent:${id}`, name }))}
                        onChange={setChoice}
                        disabled={saving}
                      />
                      {choice.startsWith("model:") && (
                        <ToolsPicker
                          servers={catalog.mcpServers}
                          selected={tools}
                          onChange={setTools}
                          disabled={saving}
                          accessToken={accessToken}
                          disconnectingIds={disconnectingIds}
                          onConnected={handleOAuthConnected}
                          onDisconnect={disconnectServer}
                        />
                      )}
                    </PromptInputTools>
                  ) : (
                    !error && <Skeleton className="h-9 w-48" />
                  )}
                  <PromptInputSubmit
                    className="chat-send ml-auto"
                    aria-label={t("conversationChat.start")}
                    title={t("conversationChat.start")}
                    disabled={!choice || saving || !prompt.trim()}
                  >
                    <ArrowUp />
                  </PromptInputSubmit>
                </PromptInputFooter>
              </PromptInput>
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                {[
                  t("conversationChat.renewalPrompt"),
                  t("conversationChat.meetingPrompt"),
                  t("conversationChat.nextStepsPrompt"),
                ].map((shortcut) => (
                  <Button
                    className="chat-starter"
                    key={shortcut}
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => setPrompt(shortcut)}
                  >
                    {shortcut}
                  </Button>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>
    </main>
  );
}

function EnabledConversations() {
  const { data, isLoading } = useUISettings();
  const router = useRouter();
  const chatEnabled = Boolean(data?.values?.enable_chat_ui);
  const enabled = chatEnabled && Boolean(data?.values?.enable_new_chat_ui);

  useEffect(() => {
    if (!isLoading && !enabled) router.replace(uiHref(chatEnabled ? "chat" : ""));
  }, [chatEnabled, enabled, isLoading, router]);

  return !isLoading && enabled ? <Conversations /> : null;
}

export default function ConversationsPage() {
  return (
    <Suspense fallback={null}>
      <EnabledConversations />
    </Suspense>
  );
}
