"use client";

import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport, type UIMessage } from "ai";
import { MessageSquare, Plus, SendHorizontal, Square } from "lucide-react";
import { parseAsString, useQueryState } from "nuqs";
import { useEffect, useMemo, useState, type FormEvent } from "react";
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
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Textarea } from "@/components/ui/textarea";
import { productNames } from "@/i18n/untranslated/productNames";
import { createApiClient, type HttpMethod } from "@/lib/http/client";

type Summary = { id: string; title: string; default_model: string | null; a2a_agent_id: string | null };
type Conversation = Summary & { messages: UIMessage[] };
type Choice = { id: string; name: string };
type Catalog = { models: Choice[]; agents: Choice[] };
type LoadState = { items: Summary[]; next_cursor: string | null };

const selectionClass = "min-w-0 max-w-full rounded-md border border-input bg-background px-3 py-2 text-sm";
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

function Thread({
  conversation,
  catalog,
  transport,
  firstPrompt,
}: {
  conversation: Conversation;
  catalog: Catalog;
  transport: DefaultChatTransport<UIMessage>;
  firstPrompt?: string;
}) {
  const { t } = useTranslation();
  const [model, setModel] = useState(conversation.default_model ?? "");
  const [draft, setDraft] = useState(firstPrompt ?? "");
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

  function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !canSend) return;
    void sendMessage({ text: draft }, conversation.a2a_agent_id ? undefined : { body: { model } });
    setDraft("");
  }

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6" aria-label={t("conversationChat.messages")}>
        <div className="mx-auto flex max-w-3xl flex-col gap-5">
          {messages.length === 0 && (
            <p className="text-sm text-muted-foreground">{t("conversationChat.emptyThread")}</p>
          )}
          {messages.map((message) => (
            <div
              key={message.id}
              className={message.role === "user" ? "max-w-[85%] self-end rounded-2xl bg-muted px-4 py-3" : "py-2"}
            >
              <span className="sr-only">
                {message.role === "user" ? t("conversationChat.you") : t("conversationChat.assistant")}
              </span>
              {message.parts.map((part, index) =>
                part.type === "text" ? (
                  <div
                    className="space-y-2 wrap-break-word text-sm leading-relaxed [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:list-decimal [&_ol]:pl-5"
                    key={index}
                  >
                    <ReactMarkdown unwrapDisallowed disallowedElements={excludedMarkdownElements}>
                      {part.text}
                    </ReactMarkdown>
                  </div>
                ) : null,
              )}
            </div>
          ))}
        </div>
      </div>
      <form onSubmit={send} className="mx-auto w-full max-w-3xl space-y-2 p-4">
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error.message}
          </p>
        )}
        {readOnly && <p className="text-sm text-muted-foreground">{t("conversationChat.readOnly")}</p>}
        <div className="rounded-2xl border bg-background p-2 focus-within:ring-1 focus-within:ring-ring">
          <Textarea
            aria-label={t("conversationChat.message")}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            disabled={readOnly}
            maxLength={32768}
            placeholder={t("conversationChat.writeMessage")}
            className="min-h-20 resize-none border-0 shadow-none focus-visible:ring-0"
          />
          <div className="flex items-center justify-between gap-3 px-1 pb-1">
            {conversation.a2a_agent_id ? (
              <span className="truncate px-2 text-sm text-muted-foreground">
                {boundAgent?.name ?? t("conversationChat.agent")}
              </span>
            ) : (
              <select
                aria-label={t("conversationChat.turnModel")}
                className={selectionClass}
                value={model}
                onChange={(event) => setModel(event.target.value)}
                disabled={busy}
              >
                {!catalog.models.some((item) => item.id === model) && <option value={model}>{model}</option>}
                {catalog.models.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            )}
            {busy ? (
              <Button type="button" onClick={() => void stop()}>
                <Square />
                {t("conversationChat.stop")}
              </Button>
            ) : (
              <Button type="submit" disabled={!canSend}>
                <SendHorizontal />
                {t("conversationChat.send")}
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

export default function ConversationsPage() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const gateway = useGateway(accessToken);
  const [id, setId] = useQueryState("conversation", parseAsString.withOptions({ history: "push" }));
  const [page, setPage] = useState<LoadState | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [choice, setChoice] = useState("");
  const [prompt, setPrompt] = useState("");
  const [rename, setRename] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const view = chatView(id, conversation, catalog);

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
    <section className="flex min-h-[36rem] h-[calc(100dvh-7rem)] overflow-hidden rounded-xl border bg-background">
      <aside
        aria-label={t("conversationChat.saved")}
        className="flex w-44 shrink-0 flex-col gap-2 overflow-y-auto border-r bg-sidebar p-3 md:w-64"
      >
        <div className="flex items-center justify-between gap-1">
          <h1 className="truncate text-sm font-semibold">{productNames.chat}</h1>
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
            className={`w-full justify-start overflow-hidden hover:bg-sidebar-accent hover:text-sidebar-accent-foreground ${id === item.id ? "bg-sidebar-accent text-sidebar-accent-foreground" : ""}`}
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
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        {error && (
          <p role="alert" className="border-b px-4 py-2 text-sm text-destructive">
            {error}
          </p>
        )}
        {view.kind === "thread" && (
          <>
            <header className="flex items-center justify-between gap-2 border-b px-4 py-2">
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
              firstPrompt={prompt}
            />
          </>
        )}
        {view.kind === "loading" && <Skeleton className="m-6 h-24" />}
        {view.kind === "draft" && (
          <form onSubmit={create} className="mx-auto my-auto w-full max-w-xl space-y-4 px-6 py-8">
            <div className="space-y-2">
              <h2 className="text-3xl font-semibold tracking-tight">{t("conversationChat.welcome")}</h2>
              <p className="text-sm text-muted-foreground">{t("conversationChat.chooseBackend")}</p>
            </div>
            <div className="flex flex-wrap gap-2">
              {[
                t("conversationChat.renewalPrompt"),
                t("conversationChat.meetingPrompt"),
                t("conversationChat.nextStepsPrompt"),
              ].map((shortcut) => (
                <Button key={shortcut} type="button" variant="outline" size="sm" onClick={() => setPrompt(shortcut)}>
                  {shortcut}
                </Button>
              ))}
            </div>
            <Textarea
              aria-label={t("conversationChat.draft")}
              placeholder={t("conversationChat.draftPlaceholder")}
              value={prompt}
              maxLength={32768}
              onChange={(event) => setPrompt(event.target.value)}
            />
            {catalog ? (
              <div className="flex flex-wrap justify-between gap-2">
                <select
                  aria-label={t("conversationChat.backend")}
                  className={selectionClass}
                  value={choice}
                  onChange={(event) => setChoice(event.target.value)}
                >
                  {!choice && <option value="">{t("conversationChat.noBackends")}</option>}
                  {!!catalog.models.length && (
                    <optgroup label={t("conversationChat.models")}>
                      {catalog.models.map((item) => (
                        <option key={item.id} value={`model:${item.id}`}>
                          {item.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {!!catalog.agents.length && (
                    <optgroup label={t("conversationChat.agents")}>
                      {catalog.agents.map((item) => (
                        <option key={item.id} value={`agent:${item.id}`}>
                          {item.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <Button type="submit" disabled={!choice || saving}>
                  {t("conversationChat.start")}
                </Button>
              </div>
            ) : (
              !error && <Skeleton className="h-9 w-48" />
            )}
          </form>
        )}
      </div>
    </section>
  );
}
