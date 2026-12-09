"use client";

import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport, type UIMessage } from "ai";
import { ArrowLeft, ArrowUp, Bot, ChevronDown, Cpu, Menu, MessageSquare, Plus, Sparkles, Square } from "lucide-react";
import { parseAsString, useQueryState } from "nuqs";
import { Suspense, useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import ReactMarkdown from "react-markdown";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGatewayBaseUrl, getGlobalLitellmHeaderName } from "@/components/networking";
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
import { Textarea } from "@/components/ui/textarea";
import { createApiClient, type HttpMethod } from "@/lib/http/client";
import { uiHref } from "@/utils/uiHref";
import "./chat-glass.css";

type Summary = { id: string; title: string; default_model: string | null; a2a_agent_id: string | null };
type Conversation = Summary & { messages: UIMessage[] };
type Choice = { id: string; name: string };
type Catalog = { models: Choice[]; agents: Choice[] };
type LoadState = { items: Summary[]; next_cursor: string | null };

const excludedMarkdownElements = ["pre", "code", "img"];
const prefix = "/v1/litellm-chat";
const chatApiClient = createApiClient({
  getBaseUrl: getGatewayBaseUrl,
  getAuthHeaderName: getGlobalLitellmHeaderName,
});

function conversationPath(id: string) {
  return `${prefix}/conversations/${encodeURIComponent(id)}`;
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
  models: Choice[];
  agents?: Choice[];
  onChange: (value: string) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation();
  const selected = [...models, ...agents].find((item) => item.id === value);
  const Icon = agents.some((agent) => agent.id === value) ? Bot : Cpu;

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        className="chat-picker-trigger"
        aria-label={label}
        disabled={disabled || (!models.length && !agents.length)}
      >
        <Icon size={16} />
        <span className="truncate">{selected?.name ?? t("conversationChat.noBackends")}</span>
        <ChevronDown size={14} />
      </DropdownMenuTrigger>
      <DropdownMenuContent className="chat-picker-popup" side="top">
        <DropdownMenuRadioGroup value={value} onValueChange={onChange}>
          {!!models.length && (
            <DropdownMenuGroup>
              <DropdownMenuLabel>{t("conversationChat.models")}</DropdownMenuLabel>
              {models.map((item) => (
                    <DropdownMenuRadioItem value={item.id} key={item.id} closeOnClick>
                  <Cpu /> {item.name}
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
}: {
  conversation: Conversation;
  catalog: Catalog;
  transport: DefaultChatTransport<UIMessage>;
  takeFirstPrompt: (conversationId: string) => string | undefined;
}) {
  const { t } = useTranslation();
  const [model, setModel] = useState(conversation.default_model ?? "");
  const [draft, setDraft] = useState("");
  const { messages, sendMessage, stop, status, error } = useChat({
    id: conversation.id,
    messages: conversation.messages,
    transport,
  });
  const busy = status === "submitted" || status === "streaming";
  const boundAgent = catalog.agents.find((agent) => agent.id === conversation.a2a_agent_id);
  const readOnly = !!conversation.a2a_agent_id && !boundAgent;
  const hasBackend = !!conversation.a2a_agent_id || !!model;
  const canSend = !readOnly && hasBackend && !!draft.trim();

  useEffect(() => {
    if (readOnly || !hasBackend) return;
    const text = takeFirstPrompt(conversation.id);
    if (text) {
      void sendMessage({ text }, conversation.a2a_agent_id ? undefined : { body: { model } });
    }
  }, [conversation.id, conversation.a2a_agent_id, hasBackend, model, readOnly, sendMessage, takeFirstPrompt]);

  function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !canSend) return;
    void sendMessage({ text: draft }, conversation.a2a_agent_id ? undefined : { body: { model } });
    setDraft("");
  }

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6" aria-label={t("conversationChat.messages")}>
        <div className="chat-measure mx-auto flex flex-col gap-5">
          {messages.length === 0 && (
            <p className="text-sm text-muted-foreground">{t("conversationChat.emptyThread")}</p>
          )}
          {messages.map((message) => (
            <div
              key={message.id}
              className={
                message.role === "user" ? "chat-user-message max-w-[85%] self-end px-4 py-3" : "flex gap-3 py-2"
              }
            >
              <span className="sr-only">
                {message.role === "user" ? t("conversationChat.you") : t("conversationChat.assistant")}
              </span>
              {message.role === "assistant" && <Sparkles aria-hidden className="chat-mark size-8 shrink-0" />}
              <div className="min-w-0 space-y-2">
                {message.parts.map((part, index) =>
                  part.type === "text" ? (
                    <div className="space-y-2 wrap-break-word text-sm leading-relaxed" key={index}>
                      <ReactMarkdown
                        unwrapDisallowed
                        disallowedElements={excludedMarkdownElements}
                        components={{
                          p: ({ children }) => <p className="whitespace-pre-line">{children}</p>,
                          ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
                          ol: ({ children, start }) => (
                            <ol className="list-decimal space-y-1 pl-5" start={start}>
                              {children}
                            </ol>
                          ),
                        }}
                      >
                        {part.text.replace(/^( {0,3})•[ \t]+/gm, "$1- ")}
                      </ReactMarkdown>
                    </div>
                  ) : null,
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
      <form onSubmit={send} className="chat-measure mx-auto w-full space-y-2 px-4 pb-6 pt-2">
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error.message}
          </p>
        )}
        {readOnly && <p className="text-sm text-muted-foreground">{t("conversationChat.readOnly")}</p>}
        <div className="chat-composer">
          <Textarea
            aria-label={t("conversationChat.message")}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            disabled={readOnly}
            maxLength={32768}
            placeholder={t("conversationChat.writeMessage")}
            className="chat-editor"
          />
          <div className="flex items-center justify-between gap-3 px-1 pb-1">
            {conversation.a2a_agent_id ? (
              <span className="chat-picker-trigger">
                <Bot size={16} />
                <span className="truncate">{boundAgent?.name ?? t("conversationChat.agent")}</span>
              </span>
            ) : (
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
            )}
            {busy ? (
              <Button
                type="button"
                size="icon"
                className="chat-send"
                aria-label={t("conversationChat.stop")}
                onClick={() => void stop()}
              >
                <Square />
              </Button>
            ) : (
              <Button
                type="submit"
                size="icon"
                className="chat-send"
                aria-label={t("conversationChat.send")}
                disabled={!canSend}
              >
                <ArrowUp />
              </Button>
            )}
          </div>
        </div>
      </form>
    </>
  );
}

function chatView(id: string | null, conversation: Conversation | null, catalog: Catalog | null) {
  if (!id) return { kind: "draft" } as const;
  if (id !== conversation?.id || !catalog) return { kind: "loading" } as const;
  return { kind: "thread", conversation, catalog } as const;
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
  const [prompt, setPrompt] = useState("");
  const firstPrompt = useRef<{ conversationId: string; text: string }>(null);
  const [rename, setRename] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const view = chatView(id, conversation, catalog);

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
      gateway.request<Choice[]>(`${prefix}/a2a-agents`),
    ])
      .then(([conversations, modelList, agents]) => {
        if (!active) return;
        const models = modelList.data.map(({ id }) => ({ id, name: id }));
        setPage(conversations);
        setCatalog({ models, agents });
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
    setError("");
    void setId(next);
  }

  function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!choice || saving) return;
    const binding = choice.startsWith("agent:")
      ? { a2a_agent_id: choice.slice(6) }
      : { default_model: choice.slice(6) };
    void mutate(async () => {
      const record = await gateway.request<Summary>(`${prefix}/conversations`, "POST", binding);
      setPage((current) => (current ? { ...current, items: [record, ...current.items] } : current));
      firstPrompt.current = prompt.trim() ? { conversationId: record.id, text: prompt } : null;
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
      setConversation((current) => (current?.id === saved.id ? { ...current, ...saved } : current));
      setPage((current) =>
        current ? { ...current, items: current.items.map((item) => (item.id === saved.id ? saved : item)) } : current,
      );
      setRename(null);
    });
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
          <a className="chat-back mt-auto" href={uiHref("")}>
            <ArrowLeft size={16} />
            {t("conversationChat.backToDashboard")}
          </a>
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
              />
            </>
          )}
          {view.kind === "loading" && <Skeleton className="m-6 h-24" />}
          {view.kind === "draft" && (
            <form onSubmit={create} className="chat-measure mx-auto my-auto w-full px-4 py-8">
              <div className="chat-welcome">
                <Sparkles aria-hidden className="chat-mark size-14" />
                <h2>{t("conversationChat.welcome")}</h2>
              </div>
              <div className="chat-composer">
                <Textarea
                  aria-label={t("conversationChat.draft")}
                  placeholder={t("conversationChat.draftPlaceholder")}
                  value={prompt}
                  maxLength={32768}
                  onChange={(event) => setPrompt(event.target.value)}
                  className="chat-editor"
                />
                <div className="flex items-center justify-between gap-3 px-1 pb-1">
                  {catalog ? (
                    <BackendPicker
                      label={t("conversationChat.backend")}
                      value={choice}
                      models={catalog.models.map(({ id, name }) => ({ id: `model:${id}`, name }))}
                      agents={catalog.agents.map(({ id, name }) => ({ id: `agent:${id}`, name }))}
                      onChange={setChoice}
                      disabled={saving}
                    />
                  ) : (
                    !error && <Skeleton className="h-9 w-48" />
                  )}
                  <Button
                    type="submit"
                    size="icon"
                    className="chat-send ml-auto"
                    aria-label={t("conversationChat.start")}
                    title={t("conversationChat.start")}
                    disabled={!choice || saving}
                  >
                    <ArrowUp />
                  </Button>
                </div>
              </div>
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
            </form>
          )}
        </div>
      </section>
    </main>
  );
}

export default function ConversationsPage() {
  return (
    <Suspense fallback={null}>
      <Conversations />
    </Suspense>
  );
}
