import { useLayoutEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowUp, CalendarDays, Check, ChevronDown, ChevronRight, Mail, NotebookPen, Plug, Plus, Square } from "lucide-react";
import type { ReactNode } from "react";
import { agents, models, tiers, type Agent } from "./catalog";
import { Button, ConversationEmptyState, ModelSelector, PromptInput, PromptInputTools } from "./chat-elements";

export function Logo({ model }: { model: string }) {
  return <img className="provider-logo" src={model.startsWith("claude") ? "/anthropic.svg" : "/openai.svg"} alt="" />;
}

export function AgentAvatar({ agent }: { agent: Agent }) {
  return <span aria-hidden="true" className="agent-avatar" data-agent={agent.id}>{agent.initials}</span>;
}

type PickerProps = {
  model: string; modelLabel: string; selectModel: (model: string, label: string) => void;
  agent?: Agent; selectAgent: (agent?: Agent) => void; toolbar?: boolean;
};

export function ChatPicker({ model, modelLabel, selectModel, agent, selectAgent, toolbar }: PickerProps) {
  const [menu, setMenu] = useState<"picker" | "models">();
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (menu) panel.current?.querySelector("button")?.focus();
  }, [menu]);
  const choose = () => { trigger.current?.focus(); setMenu(undefined); };
  return <div className="chat-picker relative" onBlur={event => { if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setMenu(undefined); }}
    onKeyDown={event => { if (event.key === "Escape" && menu) { event.stopPropagation(); choose(); } }}>
    <button ref={trigger} type="button" className="picker-trigger" aria-label={toolbar ? "Header model picker" : "Model picker"} aria-expanded={!!menu}
      onClick={() => setMenu(menu ? undefined : "picker")}><Logo model={model} /> {modelLabel} <ChevronDown size={14} /></button>
    {menu && <ModelSelector ref={panel} toolbar={toolbar}>
      {menu === "models" ? <>
        <Button type="button" variant="option" onClick={() => setMenu("picker")}><ArrowLeft size={16} /> Model choices</Button>
        {models.map(item => <Button type="button" variant="option" key={item} onClick={() => { selectModel(item, item); choose(); }}><Logo model={item} /> {item}{modelLabel === item && <Check size={15} />}</Button>)}
      </> : <>
        {tiers.map(item => <Button type="button" variant="option" key={item.name} onClick={() => { selectModel(item.model, item.name); choose(); }}><Logo model={item.model} /><span>{item.name}<small>{item.description}</small></span>{modelLabel === item.name && <Check size={15} />}</Button>)}
        <Button type="button" variant="option" onClick={() => setMenu("models")}><ChevronRight size={16} /><span>More models<small>Choose a specific provider model</small></span></Button>
        <div className="group-title">Agents</div>
        {agents.map(item => <Button type="button" variant="option" key={item.id} onClick={() => { selectAgent(item); choose(); }}><AgentAvatar agent={item} /><span>{item.name}<small>{item.description}</small></span>{agent?.id === item.id && <Check size={15} />}</Button>)}
      </>}
    </ModelSelector>}
  </div>;
}

export function Composer({ value, setValue, send, stop, busy, ready, inConversation, model, modelLabel, selectModel, agent, selectAgent }: {
  value: string; setValue: (value: string) => void; send: () => void; stop: () => void;
  busy: boolean; ready: boolean; inConversation: boolean; model: string; modelLabel: string;
  selectModel: (model: string, label: string) => void; agent?: Agent; selectAgent: (agent?: Agent) => void;
}) {
  const [menu, setMenu] = useState<"agents" | "tools">();
  const mention = value.match(/(?:^|\s)@([^\s]*)$/);
  const matches = mention ? agents.filter(item => item.name.toLowerCase().includes(mention[1].toLowerCase())) : [];
  const submit = () => { if (ready && !busy && value.trim()) { setMenu(undefined); send(); } };
  const pickAgent = (item?: Agent) => { selectAgent(item); setMenu(undefined); };
  const chooseMention = (item: Agent) => {
    pickAgent(item);
    setValue(value.slice(0, value.lastIndexOf("@")).trimEnd());
  };
  return <div className="composer-wrap">
    <PromptInput inConversation={inConversation} onSubmit={event => { event.preventDefault(); submit(); }}>
      <div className="composer-status"><span>Message</span><span><i aria-hidden="true" /> Renewal playbook available</span></div>
      <textarea className="moyai-chat-editor" aria-label="Message" placeholder="Ask anything" value={value} rows={2}
        onChange={event => setValue(event.target.value)}
        onKeyDown={event => {
          if (event.key === "Escape") setMenu(undefined);
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            if (matches.length) chooseMention(matches[0]); else submit();
          }
        }} />
      <div className="moyai-chat-composer-actions">
        <PromptInputTools className="composer-tools">
          <Button type="button" aria-label="Tools and agents" aria-expanded={!!menu} onClick={() => setMenu(menu ? undefined : "tools")}><Plus size={19} /></Button>
          <ChatPicker model={model} modelLabel={modelLabel} selectModel={selectModel} agent={agent} selectAgent={pickAgent} />
          {agent ? <button type="button" className="agent-pill selected" title="Remove agent" onClick={() => pickAgent()}><AgentAvatar agent={agent} /><span className="agent-label">{agent.name}</span> ×</button> :
            <button type="button" className="agent-pill" aria-expanded={menu === "agents"} onClick={() => setMenu(menu === "agents" ? undefined : "agents")}>Agents</button>}
          <button type="button" className="tools-chip" aria-label="Tools" aria-expanded={menu === "tools"} onClick={() => setMenu(menu === "tools" ? undefined : "tools")}><Plug size={15} /><span>Tools</span></button>
        </PromptInputTools>
        <PromptInputTools className="composer-tools">
          {busy ? <Button type="button" variant="send" aria-label="Stop response" onClick={stop}><Square size={14} fill="currentColor" /></Button> :
            <Button variant="send" aria-label="Send message" disabled={!ready || !value.trim()}><ArrowUp size={20} /></Button>}
        </PromptInputTools>
      </div>
      {menu && <div className="popover composer-popover left" onKeyDown={event => { if (event.key === "Escape") setMenu(undefined); }}>
          {menu === "tools" && <><div className="group-title">Tools</div>
            <button type="button" className="option" onClick={() => {
              setValue(value.trim() || "Use the renewal playbook to help me plan an account renewal.");
              setMenu(undefined);
            }}><Plug size={16} /><span>Renewal playbook<small>Look up the sample renewal guidance</small></span></button>
          </>}
          <div className="group-title">Agents</div>
          {agents.map(item => <button type="button" className="option" key={item.id} onClick={() => pickAgent(item)}><AgentAvatar agent={item} /><span>{item.name}<small>{item.description}</small></span></button>)}
      </div>}
      {!!matches.length && <div className="popover composer-popover left">
        {matches.map(item => <button type="button" className="option" key={item.id} onClick={() => chooseMention(item)}><AgentAvatar agent={item} /> {item.name}</button>)}
      </div>}
    </PromptInput>
  </div>;
}

const starters = [
  { label: "Draft a customer follow-up", prompt: "Draft a friendly follow-up email after a customer call.", Icon: Mail },
  { label: "Prepare for an account review", prompt: "Help me prepare an agenda for an account review.", Icon: CalendarDays },
  { label: "Find next steps in meeting notes", prompt: "Turn my meeting notes into a clear list of next steps.", Icon: NotebookPen },
];

export function ChatHome({ children, onPrompt, draft, agent }: { children: ReactNode; onPrompt: (text: string) => void; draft: string; agent?: Agent }) {
  return <section className="moyai-chat-home"><div className="moyai-chat-home-content">
    <ConversationEmptyState className="moyai-chat-home-header">
      {agent ? <AgentAvatar agent={agent} /> : <img className="home-logo" src="/litellm.svg" alt="" />}
      {!agent && <p className="greeting">Good to see you</p>}
      <h1>{agent?.name ?? "What can I help you with?"}</h1>
      <p>{agent?.description ?? "Plan a renewal, prepare for a call, or draft a follow-up."}</p>
    </ConversationEmptyState>
    {children}
    <div className="moyai-chat-home-starters" hidden={!!draft || !!agent}>
      {starters.map(({ label, prompt, Icon }) => <button key={label} onClick={() => onPrompt(prompt)}><Icon size={17} /> {label}</button>)}
    </div>
  </div></section>;
}
