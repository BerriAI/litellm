import { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Bot, ArrowDown, Check, Copy, Pencil, Plug, RotateCcw } from "lucide-react";
import { isToolUIPart, type UIMessage } from "ai";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Logo } from "./Composer";
import { titleForTool } from "./catalog";

export type SalesMessage = UIMessage<{ requestedModel?: string; resolvedModel?: string; status?: string; agentName?: string }>;
export const textOf = (message: SalesMessage) => message.parts.flatMap(part => part.type === "text" ? [part.text] : []).join("");
const bottomThreshold = 70;
const markdownPlugins = [remarkGfm];

const AssistantMarkdown = memo(function AssistantMarkdown({ text }: { text: string }) {
  return <div className="message-text message-markdown">
    <Markdown skipHtml remarkPlugins={markdownPlugins} disallowedElements={["img"]}
      components={{ table: ({ node: _node, ...props }) => <div className="message-table"><table {...props} /></div> }}>
      {text}
    </Markdown>
  </div>;
});

function MessageRow({ message, busy, agent, edit, regenerate }: {
  message: SalesMessage; busy: boolean; agent?: string;
  edit: (message: SalesMessage, text: string) => void; regenerate?: () => void;
}) {
  const [draft, setDraft] = useState<string>();
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);
  const text = textOf(message);
  const tools = message.parts.filter(part => part.type === "dynamic-tool" || isToolUIPart(part));
  const pending = tools.find(tool => tool.state === "input-streaming" || tool.state === "input-available");
  const sources = [...new Set(tools.flatMap(tool => tool.state === "output-available"
    ? [titleForTool(tool.type === "dynamic-tool" ? tool.toolName : tool.type.slice(5))] : []))];
  const model = message.metadata?.resolvedModel || message.metadata?.requestedModel;
  const assistant = message.role === "assistant";
  return <article className={assistant ? "assistant-message" : "user-message"} aria-label={assistant ? "Assistant reply" : "Your message"}>
    {assistant && agent && <div className="reply-agent">{model ? <Logo model={model} /> : <Bot size={17} />} {agent}</div>}
    {pending && busy && <div role="status" className="tool-running"><Plug size={17} /> Consulting {titleForTool(pending.type === "dynamic-tool" ? pending.toolName : pending.type.slice(5))}
      <span className="dots"><i /><i /><i /></span></div>}
    {message.parts.filter(part => part.type === "reasoning" && part.text).map((part, index) =>
      part.type === "reasoning" && <details className="reasoning" key={index}><summary>{part.state === "streaming" ? "Thinking…" : "Reasoning"}</summary><p>{part.text}</p></details>)}
    {draft !== undefined ? <form className="edit" onSubmit={event => {
      event.preventDefault(); if (draft.trim()) { edit(message, draft.trim()); setDraft(undefined); }
    }}><textarea aria-label="Edit message" autoFocus value={draft} onChange={event => setDraft(event.target.value)} /><div><button type="button" onClick={() => setDraft(undefined)}>Cancel</button><button disabled={!draft.trim()}>Send edit</button></div></form>
      : !!text && (assistant ? <AssistantMarkdown text={text} /> : <div className="message-text">{text}</div>)}
    {!!sources.length && <div className="sources"><span>Sources consulted</span>{sources.map(source => <span className="source-pill" key={source}><Plug size={13} /> {source}</span>)}</div>}
    {message.metadata?.status === "aborted" && <small>Response stopped</small>}
    {message.metadata?.status === "failed" && <small>Response failed</small>}
    {draft === undefined && !!text && <div className="message-actions">
      <button className="icon" aria-label={copied ? "Copied" : "Copy message"} onClick={async () => {
        await navigator.clipboard.writeText(text); setCopied(true);
      }}>{copied ? <Check size={16} /> : <Copy size={16} />}</button>
      {!assistant && !busy && <button className="icon" aria-label="Edit message" onClick={() => setDraft(text)}><Pencil size={16} /></button>}
      {regenerate && !busy && <button className="icon" aria-label="Regenerate reply" onClick={regenerate}><RotateCcw size={16} /></button>}
    </div>}
  </article>;
}

export function ChatMessages({ messages, busy, agent, fork }: { messages: SalesMessage[]; busy: boolean; agent?: string; fork: (message: SalesMessage, text: string) => void }) {
  const scroll = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const [showJump, setShowJump] = useState(false);
  const virtualizer = useVirtualizer({
    count: messages.length, getScrollElement: () => scroll.current, estimateSize: () => 125,
    overscan: 6, getItemKey: index => messages[index].id,
  });
  const jump = () => {
    follow.current = true;
    setShowJump(false);
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  };
  useLayoutEffect(() => {
    if (!content.current) return;
    const observer = new ResizeObserver(() => { if (follow.current) jump(); });
    observer.observe(content.current);
    jump();
    return () => observer.disconnect();
  }, []);
  useLayoutEffect(() => { if (follow.current) jump(); }, [messages, busy]);
  const lastUser = messages.findLast(message => message.role === "user");
  return <div className="transcript-wrap">
    <div className="transcript" ref={scroll} onScroll={() => {
      if (!scroll.current) return;
      const { scrollHeight, clientHeight, scrollTop } = scroll.current;
      follow.current = scrollHeight - clientHeight - scrollTop <= bottomThreshold;
      setShowJump(!follow.current);
    }}>
      <div className="virtual-track" ref={content} style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map(item => <div ref={virtualizer.measureElement} key={item.key} data-index={item.index} className="virtual-row" style={{ transform: `translateY(${item.start}px)` }}>
          <MessageRow message={messages[item.index]} busy={busy} agent={item.index === messages.length - 1 ? agent : undefined} edit={fork}
            regenerate={item.index === messages.length - 1 && messages[item.index].role === "assistant" && lastUser ? () => fork(lastUser, textOf(lastUser)) : undefined} />
        </div>)}
      </div>
    </div>
    {showJump && <button className="jump icon" aria-label="Jump to bottom" onClick={jump}><ArrowDown size={19} /></button>}
  </div>;
}
