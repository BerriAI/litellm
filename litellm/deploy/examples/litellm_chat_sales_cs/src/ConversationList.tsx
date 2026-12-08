import { useState } from "react";
import { Archive, ChevronRight, Ellipsis, Folder, ListFilter, PanelLeftClose, Pencil, Pin, Search, SquarePen, Trash2 } from "lucide-react";
import { agents, type Agent } from "./catalog";
import { AgentAvatar } from "./Composer";
import { visibleChatTitle } from "./chat-title";

export type Conversation = { id: string; title: string; default_model: string; pinned: boolean; archived: boolean; project?: string | null; created?: number };
type Props = {
  items: Conversation[]; active?: string; close: () => void; fresh: () => void; select: (id: string) => void;
  update: (id: string, change: Partial<Conversation>) => void; remove: (id: string) => void; selectAgent: (agent: Agent) => void;
  search: () => void;
};

function dateGroup(created?: number) {
  if (!created) return "Earlier";
  const now = new Date();
  const day = new Date(created * 1000);
  if (day.toDateString() === now.toDateString()) return "Today";
  now.setDate(now.getDate() - 1);
  if (day.toDateString() === now.toDateString()) return "Yesterday";
  now.setDate(now.getDate() - 6);
  return day >= now ? "Previous 7 days" : "Earlier";
}

export function ConversationList({ items, active, close, fresh, select, update, remove, selectAgent, search }: Props) {
  const [archived, setArchived] = useState(false);
  const [menu, setMenu] = useState<string>();
  const [edit, setEdit] = useState<{ id: string; title: string }>();
  const visible = items.filter(item => !item.archived);
  const projects = [...new Set(visible.flatMap(item => item.project ? [item.project] : []))].sort();
  function row(item: Conversation) {
    const title = visibleChatTitle(item.title);
    return <div className="history-row" data-active={active === item.id} key={item.id}>
      {edit?.id === item.id ? <form onSubmit={event => {
        event.preventDefault();
        if (edit.title.trim()) { update(item.id, { title: edit.title.trim() }); setEdit(undefined); }
      }}><input aria-label="Rename chat" maxLength={256} autoFocus value={edit.title} onChange={event => setEdit({ id: item.id, title: event.target.value })} onKeyDown={event => { if (event.key === "Escape") setEdit(undefined); }} /></form> :
        <button className="history-title" title={title} onClick={() => { select(item.id); setMenu(undefined); }}>{title}</button>}
      <div className="history-actions">
        <button className="icon" aria-label={item.pinned ? "Unpin chat" : "Pin chat"} onClick={() => update(item.id, { pinned: !item.pinned })}><Pin size={14} /></button>
        <button className="icon" aria-label="Chat options" aria-expanded={menu === item.id} onClick={() => setMenu(menu === item.id ? undefined : item.id)}><Ellipsis size={17} /></button>
      </div>
      {menu === item.id && <div className="popover history-popover" onKeyDown={event => { if (event.key === "Escape") setMenu(undefined); }}>
        <button className="option" onClick={() => { setEdit({ id: item.id, title }); setMenu(undefined); }}><Pencil size={15} /><span>Rename<small>Change the chat title</small></span></button>
        <button className="option" onClick={() => {
          const project = window.prompt("Project name (leave blank to remove)", item.project ?? "");
          if (project !== null) update(item.id, { project: project.trim().slice(0, 120) || null });
          setMenu(undefined);
        }}><Folder size={15} /><span>Move to project<small>Group this chat in a folder</small></span></button>
        <button className="option" onClick={() => { update(item.id, { archived: !item.archived }); setMenu(undefined); }}><Archive size={15} /><span>{item.archived ? "Unarchive" : "Archive"}<small>{item.archived ? "Bring back to history" : "Hide from history"}</small></span></button>
        <button className="option danger" onClick={() => { if (window.confirm(`Delete “${title}”?`)) remove(item.id); setMenu(undefined); }}><Trash2 size={15} /><span>Delete<small>Permanently remove this chat</small></span></button>
      </div>}
    </div>;
  }
  return <aside className="sidebar" aria-label="Chat navigation">
    <header className="sidebar-head"><img src="/litellm.svg" alt="" /> LiteLLM Chat<button aria-label="Collapse sidebar" className="icon" onClick={close}><PanelLeftClose size={19} /></button></header>
    <div className="workspace-card"><Folder size={16} /><span>Sales workspace<small>Local demo account</small></span></div>
    <nav>
      <button onClick={fresh}><SquarePen size={17} /> New chat</button>
      <button onClick={search}><Search size={17} /> Search chats</button>
      <section><h2>Agents</h2>{agents.map(agent => <button key={agent.id} title={agent.description} onClick={() => selectAgent(agent)}><AgentAvatar agent={agent} /> {agent.name}</button>)}</section>
      <section><h2>Projects</h2>{projects.length ? projects.map(project => <details key={project}><summary><Folder size={15} /> {project}<ChevronRight size={14} /></summary>{visible.filter(item => item.project === project).map(row)}</details>) : <p>Move a chat to a project from its menu.</p>}</section>
      {visible.some(item => item.pinned) && <section><h2>Pinned</h2>{visible.filter(item => item.pinned).map(row)}</section>}
      {["Today", "Yesterday", "Previous 7 days", "Earlier"].map(group => {
        const groupItems = visible.filter(item => !item.pinned && !item.project && dateGroup(item.created) === group);
        return groupItems.length > 0 && <section key={group}><h2>{group}</h2>{groupItems.map(row)}</section>;
      })}
      <button onClick={() => setArchived(!archived)}><ListFilter size={16} /> {archived ? "Hide archived" : "Archived chats"}</button>
      {archived && items.filter(item => item.archived).map(row)}
    </nav>
  </aside>;
}

export function ChatSearch({ items, close, select }: { items: Conversation[]; close: () => void; select: (id: string) => void }) {
  const [query, setQuery] = useState("");
  const results = items.map(item => ({ ...item, title: visibleChatTitle(item.title) }))
    .filter(item => query ? item.title.toLowerCase().includes(query.toLowerCase()) : !item.archived).slice(0, query ? undefined : 8);
  return <div className="shade" onClick={close}><section role="dialog" aria-modal="true" aria-label="Search chats" className="search-dialog" onClick={event => event.stopPropagation()} onKeyDown={event => { if (event.key === "Escape") close(); }}>
    <input autoFocus placeholder="Find a conversation" aria-label="Search chats" value={query} onChange={event => setQuery(event.target.value)} />
    {!query && <div className="group-title">Recent results</div>}
    {!results.length && <p>No chats found.</p>}
    {results.map(item => <button key={item.id} onClick={() => { select(item.id); close(); }}>{item.title}</button>)}
  </section></div>;
}
