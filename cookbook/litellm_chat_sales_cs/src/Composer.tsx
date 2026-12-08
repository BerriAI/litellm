import { useState } from "react";
import { ArrowLeft, ArrowUp, Bot, CalendarDays, Check, ChevronDown, ChevronRight, Mail, NotebookPen, Plug, Plus, Square } from "lucide-react";
import type { ReactNode } from "react";
import { agents, models, tiers, type Agent } from "./catalog";

export function Logo({ model }: { model: string }) {
  return <img className="provider-logo" src={model.startsWith("claude") ? "/anthropic.svg" : "/openai.svg"} alt="" />;
}

export function Composer({ value, setValue, send, stop, busy, ready, inConversation, model, modelLabel, selectModel, agent, selectAgent }: {
  value: string; setValue: (value: string) => void; send: () => void; stop: () => void;
  busy: boolean; ready: boolean; inConversation: boolean; model: string; modelLabel: string;
  selectModel: (model: string, label: string) => void; agent?: Agent; selectAgent: (agent?: Agent) => void;
}) {
  const [menu, setMenu] = useState<"picker" | "models" | "tools">();
  const mention = value.match(/(?:^|\s)@([^\s]*)$/);
  const matches = mention ? agents.filter(item => item.name.toLowerCase().includes(mention[1].toLowerCase())) : [];
  const submit = () => { if (ready && !busy && value.trim()) { setMenu(undefined); send(); } };
  const pickAgent = (item?: Agent) => { selectAgent(item); setMenu(undefined); };
  const chooseMention = (item: Agent) => {
    pickAgent(item);
    setValue(value.slice(0, value.lastIndexOf("@")).trimEnd());
  };
  return <div className="composer-wrap">
    <form className={inConversation ? "moyai-chat-conversation-composer" : "moyai-chat-home-composer"} onSubmit={event => { event.preventDefault(); submit(); }}>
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
        <div className="composer-tools">
          <button type="button" className="icon" aria-label="Tools and agents" aria-expanded={menu === "tools"} onClick={() => setMenu(menu === "tools" ? undefined : "tools")}><Plus size={19} /></button>
          {agent && <button type="button" className="agent-pill" title="Remove agent" onClick={() => pickAgent()}><Bot size={15} /> {agent.name} ×</button>}
        </div>
        <div className="composer-tools">
          <button type="button" className="picker-trigger" aria-label="Model picker" aria-expanded={menu === "picker" || menu === "models"} onClick={() => setMenu(menu === "picker" ? undefined : "picker")}><Logo model={model} /> {modelLabel} <ChevronDown size={14} /></button>
          {busy ? <button type="button" className="send" aria-label="Stop response" onClick={stop}><Square size={14} fill="currentColor" /></button> :
            <button className="send" aria-label="Send message" disabled={!ready || !value.trim()}><ArrowUp size={20} /></button>}
        </div>
      </div>
      {menu && <div className={`popover composer-popover ${menu === "tools" ? "left" : ""}`} onKeyDown={event => { if (event.key === "Escape") setMenu(undefined); }}>
        {menu === "models" ? <>
          <button type="button" className="option" onClick={() => setMenu("picker")}><ArrowLeft size={16} /> Model choices</button>
          {models.map(item => <button type="button" className="option" key={item} onClick={() => { selectModel(item, item); setMenu(undefined); }}><Logo model={item} /> {item}{modelLabel === item && <Check size={15} />}</button>)}
        </> : <>
          {menu === "tools" && <>
            <div className="group-title">Tools</div>
            <button type="button" className="option" onClick={() => {
              setValue(value.trim() || "Use the renewal playbook to help me plan an account renewal.");
              setMenu(undefined);
            }}><Plug size={16} /> Renewal playbook</button>
          </>}
          {menu === "picker" && <>
            {tiers.map(item => <button type="button" className="option" key={item.name} onClick={() => { selectModel(item.model, item.name); setMenu(undefined); }}><Logo model={item.model} /><span>{item.name}<small>{item.description}</small></span>{modelLabel === item.name && <Check size={15} />}</button>)}
            <button type="button" className="option" onClick={() => setMenu("models")}>More models <ChevronRight size={15} /></button>
          </>}
          <div className="group-title">Agents</div>
          {agents.map(item => <button type="button" className="option" key={item.id} onClick={() => pickAgent(item)}><Bot size={17} /><span>{item.name}<small>{item.description}</small></span></button>)}
        </>}
      </div>}
      {!!matches.length && <div className="popover composer-popover left">
        {matches.map(item => <button type="button" className="option" key={item.id} onClick={() => chooseMention(item)}><Bot size={16} /> {item.name}</button>)}
      </div>}
    </form>
  </div>;
}

const starters = [
  { label: "Draft a customer follow-up", prompt: "Draft a friendly follow-up email after a customer call.", Icon: Mail },
  { label: "Prepare for an account review", prompt: "Help me prepare an agenda for an account review.", Icon: CalendarDays },
  { label: "Find next steps in meeting notes", prompt: "Turn my meeting notes into a clear list of next steps.", Icon: NotebookPen },
];

export function ChatHome({ children, onPrompt, draft, agent }: { children: ReactNode; onPrompt: (text: string) => void; draft: string; agent?: Agent }) {
  return <section className="moyai-chat-home"><div className="moyai-chat-home-content">
    <header className="moyai-chat-home-header"><h1>{agent?.name ?? "What can I help you with?"}</h1></header>
    {children}
    <div className="moyai-chat-home-starters" hidden={!!draft || !!agent}>
      {starters.map(({ label, prompt, Icon }) => <button key={label} onClick={() => onPrompt(prompt)}><Icon size={17} /> {label}</button>)}
    </div>
  </div></section>;
}
