import { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, Check, Copy, Pencil, RotateCcw } from "lucide-react";
import { isToolUIPart, type UIMessage } from "ai";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AgentAvatar, Logo } from "./Composer";
import { Conversation, Message, Reasoning, Sources, Tool } from "./chat-elements";
import { titleForTool, type Agent } from "./catalog";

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
  message: SalesMessage; busy: boolean; agent?: Agent;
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
  return <Message from={assistant ? "assistant" : "user"} aria-label={assistant ? "Assistant reply" : "Your message"}>
    {assistant && (text || pending) && <div className="reply-agent">
      {agent ? <AgentAvatar agent={agent} /> : <img className="assistant-avatar" src="/litellm.svg" alt="" />}
      {agent?.name ?? "LiteLLM"} {model && <Logo model={model} />}
    </div>}
    {pending && busy && <Tool>Consulting {titleForTool(pending.type === "dynamic-tool" ? pending.toolName : pending.type.slice(5))}</Tool>}
    {message.parts.filter(part => part.type === "reasoning" && part.text).map((part, index) =>
      part.type === "reasoning" && <Reasoning key={index} streaming={part.state === "streaming"}>{part.text}</Reasoning>)}
    {draft !== undefined ? <form className="edit" onSubmit={event => {
      event.preventDefault(); if (draft.trim()) { edit(message, draft.trim()); setDraft(undefined); }
    }}><textarea aria-label="Edit message" autoFocus value={draft} onChange={event => setDraft(event.target.value)} /><div><button type="button" onClick={() => setDraft(undefined)}>Cancel</button><button disabled={!draft.trim()}>Send edit</button></div></form>
      : !!text && (assistant ? <AssistantMarkdown text={text} /> : <div className="message-text">{text}</div>)}
    {!!sources.length && <Sources sources={sources} />}
    {message.metadata?.status === "aborted" && <small>Response stopped</small>}
    {message.metadata?.status === "failed" && <small>Response failed</small>}
    {draft === undefined && !!text && <div className="message-actions">
      <button className="icon" aria-label={copied ? "Copied" : "Copy message"} onClick={async () => {
        await navigator.clipboard.writeText(text); setCopied(true);
      }}>{copied ? <Check size={16} /> : <Copy size={16} />}</button>
      {!assistant && !busy && <button className="icon" aria-label="Edit message" onClick={() => setDraft(text)}><Pencil size={16} /></button>}
      {regenerate && !busy && <button className="icon" aria-label="Regenerate reply" onClick={regenerate}><RotateCcw size={16} /></button>}
    </div>}
  </Message>;
}

export function ChatMessages({ messages, busy, agent, fork }: { messages: SalesMessage[]; busy: boolean; agent?: Agent; fork: (message: SalesMessage, text: string) => void }) {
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
  return <Conversation>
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
  </Conversation>;
}
