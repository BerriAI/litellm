// Presentation adapted from Vercel AI Elements 1.9.1. See AI-ELEMENTS-LICENSE.txt.
import { cva, type VariantProps } from "class-variance-authority";
import * as Collapsible from "@radix-ui/react-collapsible";
import type { ComponentProps, ReactNode } from "react";
import { ChevronDown, Plug } from "lucide-react";

const buttonVariants = cva("", {
  variants: { variant: { icon: "icon", send: "send", option: "option" } },
  defaultVariants: { variant: "icon" },
});

export function Button({ variant, className, ref, ...props }: ComponentProps<"button"> & VariantProps<typeof buttonVariants>) {
  return <button ref={ref} className={buttonVariants({ variant, className })} {...props} />;
}

export function Conversation(props: ComponentProps<"div">) {
  return <div className="transcript-wrap" {...props} />;
}

export function ConversationEmptyState({ className = "", ...props }: ComponentProps<"div">) {
  return <div className={`flex size-full flex-col items-center justify-center text-center ${className}`} {...props} />;
}

export function Message({ from, ...props }: ComponentProps<"article"> & { from: "assistant" | "user" }) {
  return <article className={from === "user" ? "group is-user user-message" : "group is-assistant assistant-message"} {...props} />;
}

export function PromptInputTools({ className = "", ...props }: ComponentProps<"div">) {
  return <div className={`flex min-w-0 items-center gap-1 ${className}`} {...props} />;
}

export function PromptInput({ inConversation, ...props }: ComponentProps<"form"> & { inConversation: boolean }) {
  return <form className={inConversation ? "moyai-chat-conversation-composer" : "moyai-chat-home-composer"} {...props} />;
}

export function Reasoning({ streaming, children }: { streaming: boolean; children: ReactNode }) {
  return <Collapsible.Root className="reasoning">
    <Collapsible.Trigger className="reasoning-trigger">
      <ChevronDown size={14} /> {streaming ? "Thinking…" : "Reasoning"}
    </Collapsible.Trigger>
    <Collapsible.Content><p>{children}</p></Collapsible.Content>
  </Collapsible.Root>;
}

export function Sources({ sources }: { sources: string[] }) {
  return <div className="sources">
    <span>Sources consulted</span>
    {sources.map(source => <span className="source-pill" key={source}><Plug size={13} /> {source}</span>)}
  </div>;
}

export function Tool({ children }: { children: ReactNode }) {
  return <div role="status" className="tool-running">
    <Plug size={17} /> {children}<span className="dots" aria-hidden="true"><i /><i /><i /></span>
  </div>;
}

export function ModelSelector({ toolbar = false, ...props }: ComponentProps<"div"> & { toolbar?: boolean }) {
  return <div className={`popover ${toolbar ? "model-popover" : "composer-popover"}`} {...props} />;
}
