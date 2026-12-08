import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";
import { Moon, PanelLeftOpen, Sun } from "lucide-react";
import { ChatHome, Composer } from "./Composer";
import { ChatMessages, type SalesMessage } from "./ChatMessages";
import { ConversationList, type Conversation } from "./ConversationList";
import { tiers, type Agent } from "./catalog";
import "./styles.css";

type Thread = Conversation & { messages: SalesMessage[] };
type Launch = { text: string; model: string; label: string; agent?: Agent };

async function api<T>(path: string, method = "GET", body?: object): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method, ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}),
  });
  if (!response.ok) throw Error(`${response.status}: ${response.statusText}`);
  return response.status === 204 ? undefined as T : response.json();
}

async function listChats() {
  const details = api<Record<string, { project: string | null; created: number }>>("/sales/details");
  const chats: Conversation[] = [];
  let cursor: string | null = null;
  do {
    const page: { items: Conversation[]; next_cursor: string | null } = await api(`/conversations?limit=100${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`);
    chats.push(...page.items);
    cursor = page.next_cursor;
  } while (cursor);
  const metadata = await details;
  return chats.map(chat => ({ ...chat, ...metadata[chat.id] })).sort((a, b) => (b.created ?? 0) - (a.created ?? 0));
}

function Session({ thread, launch, defaultAgent, open, fork, error }: {
  thread?: Thread; launch?: Launch; defaultAgent?: Agent; open: (text: string, settings: Launch) => Promise<void>;
  fork: (thread: Thread, message: SalesMessage, settings: Launch) => Promise<void>; error: (message: string) => void;
}) {
  const [draft, setDraft] = useState("");
  const [agent, setAgent] = useState(launch?.agent ?? defaultAgent);
  const [choice, setChoice] = useState({ model: launch?.model ?? tiers[0].model, label: launch?.label ?? "Auto" });
  const [starting, setStarting] = useState(false);
  const requestSent = useRef(false);
  const transport = useMemo(() => new DefaultChatTransport<SalesMessage>({
    api: "/api/vercel-ai/chat",
    prepareSendMessagesRequest: ({ id, messages, body }) => ({
      api: body?.agent ? `/api/agents/${String(body.agent)}/vercel-ai/chat` : "/api/vercel-ai/chat",
      body: { id, message: messages.at(-1), model: body?.model },
    }),
  }), []);
  const { messages, sendMessage, status, stop, error: turnError } = useChat<SalesMessage>({
    id: thread?.id ?? "new-draft", messages: thread?.messages, transport,
  });
  const busy = status === "submitted" || status === "streaming";
  useEffect(() => {
    if (!thread || !launch || requestSent.current) return;
    requestSent.current = true;
    void sendMessage({ text: launch.text }, { body: { model: launch.model, agent: launch.agent?.id } });
  }, [thread, launch, sendMessage]);
  async function send() {
    const text = draft.trim();
    if (!text || busy || starting) return;
    setDraft("");
    if (thread) {
      await sendMessage({ text }, { body: { model: choice.model, agent: agent?.id } });
      return;
    }
    setStarting(true);
    try { await open(text, { text, ...choice, agent }); }
    catch (reason) { error(String(reason)); setDraft(text); }
    finally { setStarting(false); }
  }
  const composer = <Composer value={draft} setValue={setDraft} send={() => void send()} busy={busy}
    stop={() => void stop()} ready={!starting} inConversation={!!messages.length} model={choice.model} modelLabel={choice.label}
    selectModel={(model, label) => setChoice({ model, label })} agent={agent} selectAgent={setAgent} />;
  if (!messages.length) return <ChatHome draft={draft} agent={agent} onPrompt={setDraft}>{composer}</ChatHome>;
  return <>
    <ChatMessages messages={messages} busy={busy} agent={agent?.name} fork={(message, text) => {
      if (thread && !busy) void fork(thread, message, { text, ...choice, agent }).catch(reason => error(String(reason)));
    }} />
    {turnError && <p className="error" role="alert">{turnError.message}</p>}
    {composer}
  </>;
}

function App() {
  const [items, setItems] = useState<Conversation[]>([]);
  const [thread, setThread] = useState<Thread>();
  const [launch, setLaunch] = useState<Launch>();
  const [agent, setAgent] = useState<Agent>();
  const [freshKey, setFreshKey] = useState(0);
  const [aside, setAside] = useState(() => matchMedia("(min-width: 760px)").matches);
  const [dark, setDark] = useState(() => localStorage.getItem("sales-theme") === "dark" || (localStorage.getItem("sales-theme") === null && matchMedia("(prefers-color-scheme: dark)").matches));
  const [error, setError] = useState("");
  const navigation = useRef(0);
  const fail = useCallback((reason: unknown) => setError(String(reason)), []);
  const refresh = useCallback(async () => setItems(await listChats()), []);
  const activate = useCallback((next?: Thread, settings?: Launch) => {
    setThread(next); setLaunch(settings); setError("");
    const url = new URL(window.location.href);
    if (next) url.searchParams.set("chat", next.id); else url.searchParams.delete("chat");
    history.replaceState(null, "", url);
  }, []);
  const select = useCallback(async (id: string) => {
    const token = ++navigation.current;
    const chosen = await api<Thread>(`/conversations/${id}`);
    if (token === navigation.current) activate(chosen);
    if (innerWidth < 760) setAside(false);
  }, [activate]);
  useEffect(() => {
    void refresh().catch(fail);
    const prior = new URLSearchParams(location.search).get("chat");
    if (prior) void select(prior).catch(fail);
  }, [fail, refresh, select]);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("sales-theme", dark ? "dark" : "light");
  }, [dark]);
  async function open(text: string, settings: Launch) {
    const token = ++navigation.current;
    const created = await api<Conversation>("/conversations", "POST", { title: text.replaceAll(/\s+/g, " ").slice(0, 65) });
    await api(`/sales/details/${created.id}`, "PUT", { project: null });
    if (token === navigation.current) activate({ ...created, messages: [] }, settings);
    await refresh();
  }
  async function fork(source: Thread, message: SalesMessage, settings: Launch) {
    const token = ++navigation.current;
    const next = await api<Thread>(`/sales/fork/${source.id}`, "POST", { message_id: message.id });
    const loaded = await api<Thread>(`/conversations/${next.id}`);
    if (token === navigation.current) activate(loaded, settings);
    await refresh();
  }
  async function update(id: string, change: Partial<Conversation>) {
    if ("project" in change) await api(`/sales/details/${id}`, "PUT", change);
    else {
      const changed = await api<Conversation>(`/conversations/${id}`, "PATCH", change);
      setThread(current => current?.id === id ? { ...current, ...changed } : current);
    }
    await refresh();
  }
  function fresh(next?: Agent) {
    navigation.current++; setAgent(next); setFreshKey(key => key + 1); activate();
    if (innerWidth < 760) setAside(false);
  }
  return <div className="chat-theme">
    {aside && <ConversationList items={items} active={thread?.id} close={() => setAside(false)} fresh={() => fresh()}
      select={id => void select(id).catch(fail)} update={(id, change) => void update(id, change).catch(fail)}
      remove={id => void api(`/conversations/${id}`, "DELETE").then(() => { if (thread?.id === id) fresh(); return refresh(); }).catch(fail)}
      selectAgent={fresh} />}
    <main className="chat-main">
      <header className="topbar">
        {!aside && <button className="icon" aria-label="Open sidebar" onClick={() => setAside(true)}><PanelLeftOpen size={20} /></button>}
        <span>{thread?.title ?? "Sales & CS Chat"}</span>
        <button className="icon theme" aria-label={dark ? "Use light theme" : "Use dark theme"} onClick={() => setDark(!dark)}>{dark ? <Sun size={19} /> : <Moon size={19} />}</button>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      <Session key={thread?.id ?? `draft-${freshKey}`} thread={thread} launch={launch} defaultAgent={agent} open={open} fork={fork} error={setError} />
    </main>
  </div>;
}

createRoot(document.getElementById("root")!).render(<App />);
