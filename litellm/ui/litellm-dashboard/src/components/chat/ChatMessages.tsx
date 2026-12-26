"use client";

import { Wrench, Copy, Check, Pencil } from "lucide-react";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Button } from "@/components/ui/button";
import { Bubble, BubbleContent } from "@/components/ui/Bubble";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";
import { Skeleton } from "@/components/ui/skeleton";
import React, { useEffect, useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { coy } from "react-syntax-highlighter/dist/esm/styles/prism";

import { useSyntaxTheme } from "@/hooks/useSyntaxTheme";
import i18n from "@/i18n/i18n";
import ReasoningContent from "@/components/chat_ui/ReasoningContent";
import MCPEventsDisplay from "@/components/chat_ui/MCPEventsDisplay";
import ResponseMetrics from "@/components/chat_ui/ResponseMetrics";
import { ChatAttachment, ChatImageAttachment, ChatMessage } from "./types";
import ChatFileChip from "./ChatFileChip";
import { isChatImageUrl } from "./imageHelpers";

const THINKING_PULSE_CSS = `
        @keyframes thinking-pulse {
          0%, 100% { opacity: 0.4; }
          50% { opacity: 1; }
        }
        .chat-thinking-text {
          animation: thinking-pulse 1.4s ease-in-out infinite;
        }
      `;

const TYPING_DOTS_CSS = `
        @keyframes chat-typing-bounce {
          0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
          30% { transform: translateY(-4px); opacity: 1; }
        }
        .chat-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background-color: var(--color-muted-foreground);
          animation: chat-typing-bounce 1.2s ease-in-out infinite;
        }
        .chat-dot:nth-child(2) { animation-delay: 0.2s; }
        .chat-dot:nth-child(3) { animation-delay: 0.4s; }
      `;

const REDACTED_KEY_PATTERNS = /token|key|secret|password|auth/i;

function redactSensitiveValues(obj: Record<string, unknown>): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (REDACTED_KEY_PATTERNS.test(k)) {
      result[k] = "[redacted]";
    } else if (Array.isArray(v)) {
      result[k] = v.map((item) =>
        item !== null && typeof item === "object" && !Array.isArray(item)
          ? redactSensitiveValues(item as Record<string, unknown>)
          : item,
      );
    } else if (v !== null && typeof v === "object") {
      result[k] = redactSensitiveValues(v as Record<string, unknown>);
    } else {
      result[k] = v;
    }
  }
  return result;
}

function formatTimestamp(ts: number): string {
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

function MarkdownCodeRenderer({
  node,
  className,
  children,
  ...props
}: React.ComponentPropsWithoutRef<"code"> & { node?: unknown }) {
  const syntaxTheme = useSyntaxTheme(coy);
  const match = /language-(\w+)/.exec(className || "");
  return match ? (
    <SyntaxHighlighter {...props} style={syntaxTheme} language={match[1]} PreTag="div" className="rounded-md my-2">
      {String(children).replace(/\n$/, "")}
    </SyntaxHighlighter>
  ) : (
    <code className={`${className ?? ""} px-1.5 py-0.5 rounded bg-muted text-sm font-mono`} {...props}>
      {children}
    </code>
  );
}

const markdownComponents: Components = {
  code: MarkdownCodeRenderer,
  a: ({ node, ...props }) => (
    <a className="text-primary underline underline-offset-2" target="_blank" rel="noopener noreferrer" {...props} />
  ),
  pre: ({ node, ...props }) => <pre className="max-w-full overflow-x-auto" {...props} />,
  h1: ({ node, ...props }) => <h1 className="mt-6 mb-2 text-xl font-semibold tracking-tight first:mt-0" {...props} />,
  h2: ({ node, ...props }) => <h2 className="mt-6 mb-2 text-lg font-semibold tracking-tight first:mt-0" {...props} />,
  h3: ({ node, ...props }) => <h3 className="mt-5 mb-2 text-base font-semibold tracking-tight first:mt-0" {...props} />,
  p: ({ node, ...props }) => <p className="my-3 first:mt-0 last:mb-0" {...props} />,
  blockquote: ({ node, ...props }) => <blockquote className="my-3 border-l-2 pl-4 text-muted-foreground" {...props} />,
  ul: ({ node, ...props }) => <ul className="my-3 list-disc space-y-1 pl-5" {...props} />,
  ol: ({ node, ...props }) => <ol className="my-3 list-decimal space-y-1 pl-5" {...props} />,
  table: ({ node, ...props }) => <Table {...props} />,
  thead: ({ node, ...props }) => <TableHeader {...props} />,
  tbody: ({ node, ...props }) => <TableBody {...props} />,
  tr: ({ node, ...props }) => <TableRow {...props} />,
  th: ({ node, ...props }) => <TableHead className="whitespace-normal py-2" {...props} />,
  td: ({ node, ...props }) => <TableCell {...props} />,
};

const markdownWithoutImages: Components = {
  ...markdownComponents,
  img: ({ alt }) => <span>{alt || i18n.t("chat.messages.imageOmitted")}</span>,
};

function ChatImage({ image, allowImages }: { image: ChatImageAttachment; allowImages: boolean }) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const { t } = useTranslation();
  if (!allowImages) return <span className="text-sm text-muted-foreground">{image.name}</span>;
  if (!isChatImageUrl(image.url) || failedUrl === image.url) {
    return (
      <div className="rounded-xl border bg-muted p-4 text-sm text-muted-foreground">
        <Trans i18nKey="chat.messages.imageUnavailable" components={{ name: <>{image.name}</> }} />
      </div>
    );
  }
  return (
    <figure className="m-0 min-w-0 space-y-1.5">
      {/* User-supplied and generated images may be data URLs or come from any configured provider. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={image.url}
        alt={image.name}
        className="max-h-96 w-full rounded-xl border object-contain"
        loading="lazy"
        referrerPolicy="no-referrer"
        onError={() => setFailedUrl(image.url)}
      />
      <Button
        variant="ghost"
        size="xs"
        nativeButton={false}
        role="link"
        render={<a href={image.url} target="_blank" rel="noopener noreferrer" download={image.name} />}
      >
        {t("chat.messages.openImage")}
      </Button>
    </figure>
  );
}

function ChatImages({ images, allowImages }: { images?: ChatAttachment[]; allowImages: boolean }) {
  if (!images?.length) return null;
  return (
    <div className={`grid gap-3 ${images.length > 1 ? "grid-cols-2" : "grid-cols-1"}`}>
      {images.map((image) =>
        image.kind === "file" ? (
          <ChatFileChip key={image.id} file={image} />
        ) : (
          <ChatImage key={image.id} image={image} allowImages={allowImages} />
        ),
      )}
    </div>
  );
}

interface UserBubbleProps {
  message: ChatMessage;
  allowImages: boolean;
  onEdit?: (messageId: string, newContent: string) => void;
  isStreaming?: boolean;
}

function UserBubble({ message, allowImages, onEdit, isStreaming }: UserBubbleProps) {
  const { t } = useTranslation();
  const [editing, setEditing] = useState(false);
  const [editValue, setEditValue] = useState(message.content);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const showEditAction = !isStreaming && Boolean(onEdit);

  useEffect(() => {
    if (editing && textareaRef.current) {
      textareaRef.current.focus();
      textareaRef.current.selectionStart = textareaRef.current.value.length;
    }
  }, [editing]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${ta.scrollHeight}px`;
  }, [editValue, editing]);

  const handleSave = () => {
    const trimmed = editValue.trim();
    const hasContent = Boolean(trimmed || message.attachments?.length);
    if (hasContent && trimmed !== message.content && onEdit) {
      onEdit(message.id, trimmed);
    }
    setEditing(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSave();
    }
    if (e.key === "Escape") {
      setEditValue(message.content);
      setEditing(false);
    }
  };

  if (editing) {
    return (
      <div className="flex flex-col items-end">
        <div className="w-[72%] bg-background border-2 border-primary rounded-xl overflow-hidden shadow-[0_0_0_3px_rgba(var(--primary)/0.1)]">
          {message.attachments?.length ? (
            <div className="p-3">
              <ChatImages images={message.attachments} allowImages={allowImages} />
            </div>
          ) : null}
          <Textarea
            ref={textareaRef}
            aria-label={t("chat.messages.editMessage")}
            value={editValue}
            onChange={(e) => setEditValue(e.target.value)}
            onKeyDown={handleKeyDown}
            className="w-full px-3.5 py-2.5 border-none outline-none resize-none text-sm leading-relaxed text-foreground font-[inherit] bg-transparent box-border min-h-[40px]"
          />
          <div className="flex justify-end gap-2 px-2.5 py-1.5 border-t">
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setEditValue(message.content);
                setEditing(false);
              }}
            >
              {t("chat.messages.cancel")}
            </Button>
            <Button size="sm" onClick={handleSave} disabled={!editValue.trim() && !message.attachments?.length}>
              {t("chat.messages.saveAndSend")}
            </Button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="group/user-message flex flex-col items-end w-full">
      <div className="moyai-chat-user-row flex min-w-0 items-end gap-1.5">
        {showEditAction && (
          <TooltipProvider delay={300}>
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    aria-label={t("chat.messages.editMessage")}
                    onClick={() => {
                      setEditValue(message.content);
                      setEditing(true);
                    }}
                    className="text-muted-foreground hover:text-foreground shrink-0 opacity-0 group-hover/user-message:opacity-100 group-focus-within/user-message:opacity-100 [@media(hover:none)]:opacity-100"
                  >
                    <Pencil className="size-3.5" />
                  </Button>
                }
              />
              <TooltipContent>
                <p>{t("chat.messages.editMessage")}</p>
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        )}
        <Bubble variant="muted" align="end" className="moyai-chat-user-bubble max-w-full">
          <BubbleContent className="space-y-3 whitespace-pre-wrap">
            <ChatImages images={message.attachments} allowImages={allowImages} />
            {message.content && <div>{message.content}</div>}
          </BubbleContent>
        </Bubble>
      </div>
      <span className="text-[11px] text-muted-foreground mt-1">{formatTimestamp(message.timestamp)}</span>
    </div>
  );
}

interface AssistantBubbleProps {
  message: ChatMessage;
  allowImages: boolean;
  isLastMessage: boolean;
  isStreaming: boolean;
  isTypingIndicator: boolean;
  mcpEvents?: ChatMessage["mcpEvents"];
  expandToolCalls: boolean;
  actions?: React.ReactNode;
}

function AssistantBubble({
  message,
  allowImages,
  isLastMessage,
  isStreaming,
  isTypingIndicator,
  mcpEvents,
  expandToolCalls,
  actions,
}: AssistantBubbleProps) {
  const { t } = useTranslation();
  const [reasoningKey, setReasoningKey] = useState(0);
  const prevStreamingRef = useRef<boolean>(isStreaming);

  useEffect(() => {
    if (prevStreamingRef.current && !isStreaming) {
      setReasoningKey((k) => k + 1);
    }
    prevStreamingRef.current = isStreaming;
  }, [isStreaming]);

  const isReceivingResponse = isLastMessage && isStreaming;
  const showReasoningPlaceholder = isReceivingResponse && !message.reasoningContent && !message.imageGeneration;
  const showReasoning = !!message.reasoningContent || showReasoningPlaceholder;

  if (isTypingIndicator) {
    if (message.imageGeneration) {
      return (
        <div role="status" className="w-full max-w-sm space-y-3">
          <Skeleton className="aspect-square w-full rounded-2xl" />
          <p className="text-sm text-muted-foreground">{t("chat.messages.creatingImage")}</p>
        </div>
      );
    }
    return (
      <div className="flex flex-col items-start">
        {message.research && (
          <p role="status" className="text-sm text-muted-foreground">
            {t("chat.messages.deepResearch")}
            {message.webSearchCount ? t("chat.messages.webSearches", { searches: message.webSearchCount }) : "…"}
          </p>
        )}
        <div className="flex items-center gap-1 px-1 py-2.5">
          <TypingDots />
        </div>
      </div>
    );
  }

  let mainContent = message.content;
  let stoppedSuffix = false;
  if (mainContent.endsWith("[stopped]")) {
    mainContent = mainContent.slice(0, -"[stopped]".length);
    stoppedSuffix = true;
  }

  return (
    <Bubble variant="ghost" className="moyai-chat-assistant-bubble w-full items-start">
      {showReasoning &&
        (showReasoningPlaceholder ? (
          <ThinkingPlaceholder />
        ) : (
          <ReasoningContent key={reasoningKey} reasoningContent={message.reasoningContent!} />
        ))}

      <BubbleContent className="w-full text-foreground">
        <ChatImages images={message.generatedImages} allowImages={allowImages} />
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={allowImages ? markdownComponents : markdownWithoutImages}
        >
          {mainContent}
        </ReactMarkdown>
        {message.citations && message.citations.length > 0 && (
          <div aria-label={t("chat.messages.sources")} className="mt-4 border-t pt-3 text-sm">
            <p className="font-medium">{t("chat.messages.sources")}</p>
            <ol className="mt-2 list-decimal space-y-1 pl-5">
              {message.citations
                .filter((citation) => /^https?:\/\//i.test(citation.url))
                .map((citation) => (
                  <li key={citation.url}>
                    <Button
                      variant="link"
                      size="sm"
                      nativeButton={false}
                      role="link"
                      className="h-auto whitespace-normal p-0 text-left"
                      render={<a href={citation.url} target="_blank" rel="noopener noreferrer" />}
                    >
                      {citation.title}
                    </Button>
                  </li>
                ))}
            </ol>
          </div>
        )}
        {stoppedSuffix && <span className="text-muted-foreground italic">{t("chat.messages.stopped")}</span>}
      </BubbleContent>

      {actions ?? (mainContent.trim() && <CopyButton text={mainContent} />)}
      {mcpEvents && mcpEvents.length > 0 && (
        <div className="mt-2 max-w-full">
          <MCPEventsDisplay events={mcpEvents} expandToolCalls={expandToolCalls} />
        </div>
      )}

      <ResponseMetrics
        timeToFirstToken={message.timeToFirstToken}
        totalLatency={message.totalLatency}
        usage={message.usage}
      />
    </Bubble>
  );
}

function CopyButton({ text }: { text: string }) {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      })
      .catch(() => {});
  };

  return (
    <div className="flex items-center gap-1 mt-1.5">
      <TooltipProvider delay={300}>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                variant="ghost"
                size="icon-xs"
                aria-label={copied ? t("chat.messages.copiedMessage") : t("chat.messages.copyMessage")}
                onClick={handleCopy}
                className={copied ? "text-success" : "text-muted-foreground hover:text-foreground"}
              >
                {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
              </Button>
            }
          />
          <TooltipContent>
            <p>{copied ? t("chat.messages.copied") : t("chat.messages.copy")}</p>
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
    </div>
  );
}

function ThinkingPlaceholder() {
  const { t } = useTranslation();
  return (
    <>
      <style>{THINKING_PULSE_CSS}</style>
      <div className="inline-flex items-center gap-1.5 px-2.5 mb-2 bg-muted/50 border rounded-lg text-xs text-muted-foreground">
        <span className="chat-thinking-text py-1">{t("chat.messages.thinking")}</span>
      </div>
    </>
  );
}

function TypingDots() {
  return (
    <>
      <style>{TYPING_DOTS_CSS}</style>
      <div className="chat-dot" />
      <div className="chat-dot" />
      <div className="chat-dot" />
    </>
  );
}

interface ToolCardProps {
  message: ChatMessage;
}

function ToolCard({ message }: ToolCardProps) {
  const { t } = useTranslation();
  const redactedArgs = message.toolArgs ? redactSensitiveValues(message.toolArgs) : undefined;
  const [open, setOpen] = useState(false);

  return (
    <div className="max-w-[80%]">
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger className="flex items-center gap-1.5 text-[13px] px-3 py-2 border rounded-lg bg-muted/50 hover:bg-muted transition-colors w-full text-left">
          <Wrench className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="font-medium text-foreground">{message.toolName ?? t("chat.messages.toolCall")}</span>
        </CollapsibleTrigger>
        <CollapsibleContent className="border border-t-0 rounded-b-lg px-3 py-2 bg-muted/30">
          {redactedArgs !== undefined && (
            <div className={message.toolResult ? "mb-3" : ""}>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mb-1">
                {t("chat.messages.arguments")}
              </div>
              <pre className="m-0 p-2 bg-muted rounded-md text-xs font-mono whitespace-pre-wrap break-words text-foreground">
                {JSON.stringify(redactedArgs, null, 2)}
              </pre>
            </div>
          )}
          {message.toolResult && (
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mb-1">
                {t("chat.messages.result")}
              </div>
              <div className="text-[13px] text-foreground whitespace-pre-wrap break-words font-mono">
                {message.toolResult}
              </div>
            </div>
          )}
        </CollapsibleContent>
      </Collapsible>
      <div className="text-[11px] text-muted-foreground mt-1">{formatTimestamp(message.timestamp)}</div>
    </div>
  );
}

interface Props {
  messages: ChatMessage[];
  isStreaming: boolean;
  expandToolCalls?: boolean;
  onEditMessage?: (messageId: string, newContent: string) => void;
}

interface ChatMessageContentProps {
  message: ChatMessage;
  actions?: React.ReactNode;
  allowImages?: boolean;
  isStreaming?: boolean;
  isLastMessage?: boolean;
  expandToolCalls?: boolean;
  onEditMessage?: (messageId: string, newContent: string) => void;
}

export function ChatMessageContent({
  message,
  allowImages = true,
  isStreaming = false,
  isLastMessage = true,
  expandToolCalls = false,
  onEditMessage,
  actions,
}: ChatMessageContentProps) {
  if (message.role === "user") {
    return <UserBubble message={message} allowImages={allowImages} onEdit={onEditMessage} isStreaming={isStreaming} />;
  }

  if (message.role === "tool") {
    return <ToolCard message={message} />;
  }

  const isEmptyResponse = message.content === "" && !message.generatedImages?.length;
  return (
    <AssistantBubble
      message={message}
      allowImages={allowImages}
      isLastMessage={isLastMessage}
      isStreaming={isStreaming}
      isTypingIndicator={isLastMessage && isStreaming && isEmptyResponse}
      mcpEvents={message.mcpEvents}
      expandToolCalls={expandToolCalls}
      actions={actions}
    />
  );
}

const ChatMessages: React.FC<Props> = ({ messages, isStreaming, expandToolCalls = false, onEditMessage }) => {
  return (
    <div className="flex flex-col gap-4">
      {messages.map((message, index) => (
        <ChatMessageContent
          key={message.id}
          message={message}
          isLastMessage={index === messages.length - 1}
          isStreaming={isStreaming}
          expandToolCalls={expandToolCalls}
          onEditMessage={onEditMessage}
        />
      ))}
    </div>
  );
};

export default ChatMessages;
