"use client";

import React, { useCallback, useEffect, useRef, useState, useLayoutEffect } from "react";
import { Plus, ChevronDown, ChevronsUpDown, Paperclip, ImageIcon, BookOpen, X } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { toast } from "@/lib/toast";
import { useRouter } from "next/navigation";
import { useChatShell } from "@/contexts/ChatShellContext";
import { getChatRoutes } from "@/components/chat/ChatShell";
import ChatMessages from "@/components/chat/ChatMessages";
import MCPConnectPicker from "@/components/chat/MCPConnectPicker";
import { useChatToolDiscovery } from "@/components/chat/useChatToolDiscovery";
import { useExpandToolCalls } from "@/components/chat/useExpandToolCalls";
import { fetchAvailableModels, type ModelGroup } from "@/components/llm_calls/fetch_models";
import type { AssistantMessageUpdate, ChatAttachment, ChatMessage } from "@/components/chat/types";
import ChatModelPicker, { isChatModel, modelChatMode, type ChatMode } from "@/components/chat/ChatModelPicker";
import MoyaiChatComposer from "@/components/chat/moyai/MoyaiChatComposer";
import MoyaiChatHome from "@/components/chat/moyai/MoyaiChatHome";
import { useBackgroundChat } from "@/components/chat/useBackgroundChat";
import { runChatRequest } from "@/components/chat/runChatRequest";
import { readChatAttachment, MAX_CHAT_ATTACHMENTS, CHAT_ATTACHMENT_ACCEPT } from "@/components/chat/attachmentHelpers";
import ChatFileChip from "@/components/chat/ChatFileChip";
import { useQueryState } from "nuqs";
import { useTranslation } from "react-i18next";

const LOCALSTORAGE_MODEL_KEY = "litellm_chat_selected_model";

type ReplayMessage = Pick<ChatMessage, "role" | "content" | "attachments" | "generatedImages" | "mcpEvents">;

function requestHistories(
  override: ReplayMessage[] | undefined,
  previousResponseId: string | null,
  conversation: { messages: ReplayMessage[] } | undefined | null,
  userMessage: ReplayMessage,
): { fullHistory: ReplayMessage[]; history: ReplayMessage[] } {
  const fullHistory = [...(override ?? conversation?.messages ?? []), userMessage];
  return { fullHistory, history: previousResponseId ? [userMessage] : fullHistory };
}

function hasMessageContent(text: string, images: ChatAttachment[], mode: ChatMode): boolean {
  return Boolean(text.trim()) || (mode === "chat" && images.length > 0);
}

function AttachmentPreview({
  attachments,
  disabled,
  onRemove,
}: {
  attachments: ChatAttachment[];
  disabled: boolean;
  onRemove: (id: string) => void;
}) {
  const { t } = useTranslation();
  if (!attachments.length) return null;
  return (
    <div className="flex w-full flex-wrap gap-3 px-4 pt-4" aria-label={t("chat.page.attachedFiles")}>
      {attachments.map((attachment) => (
        <div key={attachment.id} className={attachment.kind === "file" ? "relative max-w-64" : "relative w-20"}>
          {attachment.kind === "file" ? (
            <ChatFileChip file={attachment} />
          ) : (
            <>
              {/* User attachments use local data URLs, not the image optimizer. */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={attachment.url} alt={attachment.name} className="h-20 w-20 rounded-xl border object-cover" />
              <p className="mt-1 truncate text-[11px] text-muted-foreground">{attachment.name}</p>
            </>
          )}
          <Button
            type="button"
            variant="secondary"
            size="icon-xs"
            aria-label={t("chat.page.removeAttachment", { name: attachment.name })}
            className="absolute -right-2 -top-2 rounded-full"
            disabled={disabled}
            onClick={() => onRemove(attachment.id)}
          >
            <X className="size-3" />
          </Button>
        </div>
      ))}
    </div>
  );
}

export default function ChatConversationPage() {
  const { t } = useTranslation();
  const [, setConversationIdInUrl] = useQueryState("id", { history: "push" });
  const router = useRouter();
  const {
    accessToken,
    selectedMCPServers,
    setSelectedMCPServers,
    activeConversationId,
    activeConversation,
    storageUnavailable,
    staleId,
    createConversation,
    appendMessage,
    updateLastAssistantMessage,
    truncateFromMessage,
  } = useChatShell();
  const discoverTools = useChatToolDiscovery(accessToken);

  const [selectedModel, setSelectedModel] = useState<string | null>(null);
  const [models, setModels] = useState<ModelGroup[]>([]);
  const [mode, setMode] = useState<ChatMode>("chat");
  const [research, setResearch] = useState(false);
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [attachmentError, setAttachmentError] = useState<string | null>(null);
  const [isReadingAttachments, setIsReadingAttachments] = useState(false);
  const attachmentInputRef = useRef<HTMLInputElement>(null);
  const readAttachmentsRef = useRef(false);
  const draftVersionRef = useRef(0);
  const [isLoadingModels, setIsLoadingModels] = useState(true);

  const [responsesSessionId, setResponsesSessionId] = useState<string | null>(null);
  const [resendsHistory, setResendsHistory] = useState(false);
  const responsesSessionGenerationRef = useRef(0);
  const previousResponsesConversationRef = useRef(activeConversationId);
  const [prevConversationIdForSessionReset, setPrevConversationIdForSessionReset] = useState(activeConversationId);
  const [isRequestInFlight, setIsStreaming] = useState(false);
  const [cancelOnAcceptance, setCancelOnAcceptance] = useState<string | null>(null);
  const backgroundRequestRef = useRef(false);
  const lastMessage = activeConversation?.messages.at(-1);
  const background = useBackgroundChat(
    activeConversationId,
    lastMessage?.backgroundRun,
    accessToken,
    updateLastAssistantMessage,
  );
  const { pending: backgroundPending, cancelling: backgroundCancelling, cancel: cancelBackground } = background;
  useEffect(() => {
    if (!backgroundPending || backgroundCancelling || !activeConversationId) return;
    if (cancelOnAcceptance !== activeConversationId) return;
    void cancelBackground().then(() => {
      setCancelOnAcceptance((current) => (current === activeConversationId ? null : current));
    });
  }, [activeConversationId, backgroundPending, backgroundCancelling, cancelBackground, cancelOnAcceptance]);

  const isStreaming = isRequestInFlight || background.pending;
  const supportsBackground = models.some(
    (model) => model.model_group === selectedModel && model.supports_background_chat,
  );
  const useBackground = mode === "chat" && supportsBackground && !storageUnavailable;
  const canResearch =
    useBackground &&
    models.some(
      (model) => model.model_group === selectedModel && model.supports_web_search && model.supports_reasoning,
    );
  let researchUnavailableReason = t("chat.page.researchUnavailable.noWebSearch");
  if (!useBackground) researchUnavailableReason = t("chat.page.researchUnavailable.noBackground");
  if (storageUnavailable) researchUnavailableReason = t("chat.page.researchUnavailable.noStorage");
  const [inputText, setInputText] = useState("");
  const [mcpPopoverOpen, setMcpPopoverOpen] = useState(false);
  const [expandToolCalls, setExpandToolCalls] = useExpandToolCalls();
  const [storageBannerDismissed, setStorageBannerDismissed] = useState(false);

  const abortControllerRef = useRef<AbortController | null>(null);
  const requestConversationRef = useRef<string | null>(null);
  const messagesScrollRef = useRef<HTMLDivElement>(null);
  const [showScrollButton, setShowScrollButton] = useState(false);
  const streamScrollLock = useRef<number | null>(null);

  useEffect(() => {
    if (staleId) router.replace(getChatRoutes().chats);
  }, [staleId, router]);

  // Load models
  useEffect(() => {
    if (!accessToken) return;
    fetchAvailableModels(accessToken)
      .then((data) => {
        const available = (data || []).filter(isChatModel);
        const names = available.map((model) => model.model_group);
        setModels(available);
        try {
          const saved = localStorage.getItem(LOCALSTORAGE_MODEL_KEY);
          if (saved && names.includes(saved)) {
            setSelectedModel(saved);
            setMode(modelChatMode(available.find((model) => model.model_group === saved)!));
            return;
          }
        } catch {
          // ignore parse errors
        }
        if (names.length > 0) {
          setSelectedModel(names[0]);
          setMode(modelChatMode(available[0]));
        }
      })
      .catch(() => toast.error(t("chat.page.errors.loadModels")))
      .finally(() => setIsLoadingModels(false));
  }, [accessToken, t]);

  useLayoutEffect(() => {
    if (
      previousResponsesConversationRef.current !== null &&
      previousResponsesConversationRef.current !== activeConversationId
    ) {
      responsesSessionGenerationRef.current += 1;
    }
    previousResponsesConversationRef.current = activeConversationId;
  }, [activeConversationId]);

  // Reset the responses session when switching between conversations so that
  // previous_response_id from conversation A is never sent for conversation B.
  if (activeConversationId !== prevConversationIdForSessionReset) {
    setPrevConversationIdForSessionReset(activeConversationId);
    setResponsesSessionId(null);
    setResendsHistory(false);
    setAttachments([]);
    setAttachmentError(null);
    setInputText("");
  }

  useEffect(() => {
    draftVersionRef.current += 1;
    if (abortControllerRef.current && requestConversationRef.current !== activeConversationId) {
      abortControllerRef.current.abort();
    }
  }, [activeConversationId]);

  const selectModel = useCallback(
    (model: ModelGroup) => {
      if (modelChatMode(model) === "image" && attachments.length > 0) {
        setAttachmentError(t("chat.page.errors.removeAttachmentsForImage"));
        return;
      }
      responsesSessionGenerationRef.current += 1;
      setResearch(false);
      setSelectedModel(model.model_group);
      setMode(modelChatMode(model));
      setResponsesSessionId(null);
      setResendsHistory(false);
      setAttachmentError(null);
      try {
        localStorage.setItem(LOCALSTORAGE_MODEL_KEY, model.model_group);
      } catch {
        return;
      }
    },
    [attachments.length, t],
  );

  const addAttachments = async (files: File[]) => {
    if (mode !== "chat" || files.length === 0) return;
    if (isStreaming || readAttachmentsRef.current) return;
    if (attachments.length + files.length > MAX_CHAT_ATTACHMENTS) {
      setAttachmentError(t("chat.page.errors.tooManyAttachments", { max: MAX_CHAT_ATTACHMENTS }));
      return;
    }
    const draftVersion = draftVersionRef.current;
    readAttachmentsRef.current = true;
    setIsReadingAttachments(true);
    setAttachmentError(null);
    try {
      const images = await Promise.all(files.map(readChatAttachment));
      if (draftVersion === draftVersionRef.current) setAttachments((current) => [...current, ...images]);
    } catch (error) {
      if (draftVersion === draftVersionRef.current)
        setAttachmentError(error instanceof Error ? error.message : t("chat.page.errors.unreadableFiles"));
    } finally {
      readAttachmentsRef.current = false;
      setIsReadingAttachments(false);
    }
  };

  const handleAttachmentInput = (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    void addAttachments(files);
  };

  useEffect(
    () => () => {
      abortControllerRef.current?.abort();
      draftVersionRef.current += 1;
    },
    [],
  );

  const handleSend = useCallback(
    async ({
      text,
      historyOverride,
      attachmentOverride,
      generationModel,
      research: researchRequested,
    }: {
      text: string;
      historyOverride?: ReplayMessage[];
      attachmentOverride?: ChatAttachment[];
      generationModel?: string;
      research: boolean;
    }) => {
      const trimmed = text.trim();
      const images = attachmentOverride ?? attachments;
      const requestMode = generationModel ? "image" : mode;
      const model = generationModel ?? selectedModel;
      const doResearch = requestMode === "chat" && researchRequested;
      if (doResearch && !canResearch) {
        setAttachmentError(t("chat.page.errors.researchBlocked"));
        return;
      }
      if (!hasMessageContent(trimmed, images, requestMode) || !model) return;
      if (isStreaming || abortControllerRef.current || readAttachmentsRef.current) return;
      const sessionGeneration = responsesSessionGenerationRef.current;
      setInputText("");

      let convId = activeConversationId;
      if (!convId) {
        convId = createConversation(model);
        setResponsesSessionId(null); // new conversation starts a fresh session
        setResendsHistory(false);
        setConversationIdInUrl(convId);
      }

      const imageGeneration = requestMode === "image" ? { model, prompt: trimmed } : undefined;
      const userMessage = {
        role: "user" as const,
        content: trimmed,
        attachments: images.length > 0 ? images : undefined,
        imageGeneration,
        research: doResearch,
      };
      appendMessage(convId, userMessage);
      const assistantMessage = { role: "assistant" as const, content: "", imageGeneration, research: doResearch };
      appendMessage(convId, assistantMessage);
      setAttachments([]);
      setAttachmentError(null);

      setIsStreaming(true);
      setCancelOnAcceptance(null);
      abortControllerRef.current = new AbortController();
      requestConversationRef.current = convId;

      // When historyOverride is set (edit / retry), the existing server-side
      // session chain covers messages that were just truncated and is no longer
      // valid for the rewritten history.  Eagerly clear the session so that a
      // failed/aborted edit does not leave a stale session ID that contaminates
      // the next regular send.
      if (historyOverride) {
        setResponsesSessionId(null);
      }

      // On a normal continuation turn with an active session, the Responses API
      // already holds the prior context server-side, so we only pass the new
      // user message (sending the full history would double-count it).
      //
      // On the very first turn (no session yet), we send the full history.
      const previousResponseId = historyOverride || resendsHistory ? null : responsesSessionId;

      const { fullHistory, history } = requestHistories(
        historyOverride,
        previousResponseId,
        activeConversation,
        userMessage,
      );
      const requestController = abortControllerRef.current;

      const request = {
        model,
        mode: requestMode,
        prompt: trimmed,
        accessToken,
        signal: requestController.signal,
        messages: history,
        previousResponseId,
        resendHistory: () => {
          setResendsHistory(true);
          return fullHistory;
        },
        background: requestMode === "chat" && useBackground,
        research: doResearch,
        mcpServers: selectedMCPServers,
        onResponseId: (id: string | null) => {
          if (responsesSessionGenerationRef.current === sessionGeneration) setResponsesSessionId(id);
        },
        onUpdate: (updates: AssistantMessageUpdate) => updateLastAssistantMessage(convId, updates),
      };
      backgroundRequestRef.current = request.background;
      try {
        await runChatRequest(request, t);
      } finally {
        if (abortControllerRef.current === requestController) {
          setIsStreaming(false);
          abortControllerRef.current = null;
          requestConversationRef.current = null;
        }
      }
    },
    [
      activeConversationId,
      activeConversation,
      selectedModel,
      selectedMCPServers,
      canResearch,
      mode,
      attachments,
      accessToken,
      createConversation,
      appendMessage,
      updateLastAssistantMessage,
      isStreaming,
      responsesSessionId,
      resendsHistory,
      useBackground,
      setConversationIdInUrl,
      t,
    ],
  );

  const handleStop = () => {
    if (background.pending) {
      void background.cancel();
      return;
    }
    if (backgroundRequestRef.current) {
      setCancelOnAcceptance(activeConversationId);
      return;
    }
    abortControllerRef.current?.abort();
  };

  const handleEditAndResend = useCallback(
    (messageId: string, newContent: string) => {
      if (!activeConversationId || isStreaming) return;
      if (abortControllerRef.current || readAttachmentsRef.current) return;
      // Compute the truncated history synchronously before the async state update lands,
      // so handleSend receives the correct pre-edit context rather than the stale closure value.
      const msgs = activeConversation?.messages ?? [];
      const idx = msgs.findIndex((m) => m.id === messageId);
      if (idx < 0) return;
      const original = msgs[idx];
      if (!original.imageGeneration && (mode !== "chat" || !selectedModel)) {
        setAttachmentError(t("chat.page.errors.resendNeedsChatModel"));
        return;
      }
      if (!newContent.trim() && !original.attachments?.length) return;
      if (original.research && !canResearch) {
        setAttachmentError(t("chat.page.errors.resendNeedsResearchModel"));
        return;
      }
      const priorMessages = msgs.slice(0, idx);
      truncateFromMessage(activeConversationId, messageId);
      const editedRequest = {
        text: newContent,
        historyOverride: priorMessages,
        attachmentOverride: original.attachments ?? [],
        generationModel: original.imageGeneration?.model,
        research: original.research ?? false,
      };
      handleSend(editedRequest);
    },
    [
      activeConversationId,
      isStreaming,
      activeConversation,
      truncateFromMessage,
      handleSend,
      mode,
      selectedModel,
      canResearch,
      t,
    ],
  );

  // Track scroll position to show/hide scroll-to-bottom button
  useEffect(() => {
    const el = messagesScrollRef.current;
    if (!el) return;
    const onScroll = () => {
      const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
      setShowScrollButton(distFromBottom > 120);
      if (streamScrollLock.current !== null) {
        streamScrollLock.current = el.scrollTop; // track user-initiated scroll
      }
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [activeConversation]);

  // Start/stop the scroll lock when streaming begins/ends
  useEffect(() => {
    const el = messagesScrollRef.current;
    if (isStreaming) {
      streamScrollLock.current = el?.scrollTop ?? 0;
    } else {
      streamScrollLock.current = null;
    }
  }, [isStreaming]);

  // After every render during streaming, restore the locked scroll position
  useLayoutEffect(() => {
    if (streamScrollLock.current === null) return;
    const el = messagesScrollRef.current;
    if (!el) return;
    el.scrollTop = streamScrollLock.current;
  });

  // Scroll to bottom only when message COUNT increases (new message added)
  const prevMsgCountRef = useRef(0);
  useLayoutEffect(() => {
    const count = activeConversation?.messages?.length ?? 0;
    const prev = prevMsgCountRef.current;
    prevMsgCountRef.current = count;
    if (count > prev) {
      const el = messagesScrollRef.current;
      if (el) el.scrollTop = el.scrollHeight;
    }
  }, [activeConversation?.messages]);

  const showBlankState = !activeConversation || activeConversation.messages.length === 0;

  const backgroundHint = () => {
    if (background.cancelling || (isRequestInFlight && cancelOnAcceptance === activeConversationId))
      return t("chat.page.backgroundHint.cancelling");
    if (background.pending && storageUnavailable) return t("chat.page.backgroundHint.unsaved");
    if (background.pending) return t("chat.page.backgroundHint.running");
    if (useBackground || (!isStreaming && !isRequestInFlight)) return null;
    return t("chat.page.backgroundHint.unavailable");
  };

  const inputBar = (inConversation: boolean) => {
    const hint = mode === "chat" || background.pending ? backgroundHint() : null;
    const defaultPlaceholder = inConversation
      ? t("chat.page.placeholder.conversation")
      : t("chat.page.placeholder.home");
    const chatPlaceholder = research ? t("chat.page.placeholder.research") : defaultPlaceholder;
    const preparing = isLoadingModels || isReadingAttachments;
    const researchBlocked = research && !canResearch;
    const submitDisabled =
      !hasMessageContent(inputText, attachments, mode) || !selectedModel || preparing || researchBlocked;
    return (
      <div
        onDragOver={(event) => {
          if (mode === "chat" && event.dataTransfer.types.includes("Files")) event.preventDefault();
        }}
        onDrop={(event) => {
          if (mode === "chat" && event.dataTransfer.files.length) {
            event.preventDefault();
            void addAttachments(Array.from(event.dataTransfer.files));
          }
        }}
      >
        <MoyaiChatComposer
          inConversation={inConversation}
          value={inputText}
          onChange={setInputText}
          onSubmit={() => void handleSend({ text: inputText, research })}
          onCancel={handleStop}
          placeholder={mode === "image" ? t("chat.page.placeholder.image") : chatPlaceholder}
          isLoading={isStreaming}
          submitLabel={mode === "image" ? t("chat.page.submit.generateImage") : t("chat.page.submit.send")}
          submitDisabled={submitDisabled}
          onPaste={(event) => {
            const images = Array.from(event.clipboardData.files).filter((file) => file.type.startsWith("image/"));
            if (mode === "chat" && images.length > 0) {
              event.preventDefault();
              void addAttachments(images);
            }
          }}
          attachmentPreview={
            <AttachmentPreview
              attachments={attachments}
              disabled={isStreaming}
              onRemove={(id) => setAttachments((current) => current.filter((item) => item.id !== id))}
            />
          }
          modelPicker={
            <ChatModelPicker
              models={models}
              selectedModel={selectedModel}
              loading={isLoadingModels}
              disabled={isStreaming || isReadingAttachments}
              onSelect={selectModel}
            />
          }
          tools={
            mode === "chat" ? (
              <>
                <input
                  ref={attachmentInputRef}
                  type="file"
                  accept={CHAT_ATTACHMENT_ACCEPT}
                  multiple
                  aria-label={t("chat.page.uploadFiles")}
                  className="sr-only"
                  disabled={isStreaming || isReadingAttachments}
                  onChange={handleAttachmentInput}
                />
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-sm"
                  aria-label={t("chat.page.attachFiles")}
                  title={t("chat.page.attachFilesHint")}
                  disabled={isStreaming || isReadingAttachments || attachments.length >= MAX_CHAT_ATTACHMENTS}
                  onClick={() => attachmentInputRef.current?.click()}
                >
                  <Paperclip className="size-4" />
                </Button>
                <Popover open={mcpPopoverOpen} onOpenChange={setMcpPopoverOpen}>
                  <PopoverTrigger
                    render={
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={isStreaming}
                        aria-label={t("chat.page.connectTools")}
                        className="gap-1.5 text-muted-foreground"
                      >
                        <Plus className="size-3.5" />
                        <span>{t("chat.page.tools")}</span>
                        {selectedMCPServers.length > 0 && (
                          <span className="text-primary">{selectedMCPServers.length}</span>
                        )}
                      </Button>
                    }
                  />
                  <PopoverContent
                    side="top"
                    align="start"
                    aria-label={t("chat.page.tools")}
                    className="chat-theme max-h-[min(26rem,var(--available-height))] w-80 max-w-[calc(100vw-2rem)] gap-0 p-1"
                  >
                    <div className="border-b pb-1">
                      <Button
                        variant="ghost"
                        size="sm"
                        className="w-full justify-start gap-3 px-2"
                        aria-pressed={research}
                        disabled={!canResearch}
                        onClick={() => {
                          setResearch(!research);
                          setMcpPopoverOpen(false);
                        }}
                      >
                        <BookOpen className="size-4" />
                        {t("chat.page.deepResearch")}
                      </Button>
                      {!canResearch && (
                        <p className="pb-2 pl-9 pr-2 text-xs text-muted-foreground">{researchUnavailableReason}</p>
                      )}
                      <label
                        htmlFor="chat-auto-expand-tool-output"
                        className="flex w-full cursor-pointer items-center gap-3 rounded-md px-2 py-2 text-left text-sm hover:bg-muted focus-within:ring-2 focus-within:ring-ring"
                      >
                        <ChevronsUpDown className="mt-0.5 size-4 shrink-0 self-start text-muted-foreground" />
                        <span className="min-w-0 flex-1">
                          <span id="chat-auto-expand-tool-output-title" className="block font-medium">
                            {t("chat.page.autoExpandToolOutput")}
                          </span>
                          <span
                            id="chat-auto-expand-tool-output-description"
                            className="mt-0.5 block text-xs font-normal text-muted-foreground"
                          >
                            {t("chat.page.autoExpandToolOutputDescription")}
                          </span>
                        </span>
                        <Switch
                          id="chat-auto-expand-tool-output"
                          size="sm"
                          aria-labelledby="chat-auto-expand-tool-output-title"
                          aria-describedby="chat-auto-expand-tool-output-description"
                          checked={expandToolCalls}
                          onCheckedChange={setExpandToolCalls}
                        />
                      </label>
                    </div>
                    <MCPConnectPicker
                      key={accessToken}
                      accessToken={accessToken}
                      discoverTools={discoverTools}
                      selectedServers={selectedMCPServers}
                      onChange={setSelectedMCPServers}
                    />
                  </PopoverContent>
                </Popover>
                {research && (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isStreaming}
                    aria-label={t("chat.page.turnOffDeepResearch")}
                    onClick={() => setResearch(false)}
                  >
                    <BookOpen className="size-3.5" />
                    {t("chat.page.deepResearch")}
                    <X className="size-3.5" />
                  </Button>
                )}
              </>
            ) : (
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                <ImageIcon className="size-4" />
                {t("chat.page.imageModeTools")}
              </span>
            )
          }
        />
        {isReadingAttachments && (
          <p role="status" className="mt-2 text-xs text-muted-foreground">
            {t("chat.page.preparingFiles")}
          </p>
        )}
        {attachments.some((attachment) => attachment.kind === "file") && (
          <p className="mt-2 text-xs text-muted-foreground">{t("chat.page.fileSupportNote")}</p>
        )}
        {attachmentError && (
          <p role="alert" className="mt-2 text-sm text-destructive">
            {attachmentError}
          </p>
        )}
        {!isLoadingModels && !selectedModel && (
          <p className="mt-2 text-sm text-muted-foreground">
            {mode === "image" ? t("chat.page.noImageModels") : t("chat.page.noChatModels")}
          </p>
        )}
        {background.connectionError && (
          <div role="alert" className="mt-2 flex items-center gap-2 text-sm text-destructive">
            <span>{background.connectionError}</span>
            <Button variant="ghost" size="sm" onClick={background.reconnect}>
              {t("chat.page.reconnect")}
            </Button>
          </div>
        )}
        {lastMessage?.backgroundError && (
          <p role="alert" className="mt-2 text-sm text-destructive">
            {lastMessage.backgroundError}
          </p>
        )}
        {lastMessage?.backgroundRun?.status === "cancelled" && (
          <p role="status" className="mt-2 text-xs text-muted-foreground">
            {t("chat.page.cancellationRequested")}
          </p>
        )}
        {hint && (
          <p role="status" className="mt-2 text-xs text-muted-foreground">
            {hint}
          </p>
        )}
      </div>
    );
  };

  return (
    <>
      {storageUnavailable && !storageBannerDismissed && (
        <div className="bg-warning/10 border-b border-warning/20 px-5 py-1.5 text-[13px] text-warning flex justify-between items-center">
          <span>{t("chat.page.storageBanner")}</span>
          <Button
            variant="ghost"
            size="icon-xs"
            onClick={() => setStorageBannerDismissed(true)}
            className="text-warning hover:bg-warning/15 hover:text-warning/80"
          >
            <X className="size-3.5" />
          </Button>
        </div>
      )}

      <div className="flex-1 min-h-0 overflow-hidden flex flex-col">
        {showBlankState ? (
          <MoyaiChatHome
            imageMode={mode === "image"}
            researchMode={research}
            draft={inputText}
            busy={isStreaming}
            onPrompt={setInputText}
          >
            {inputBar(false)}
          </MoyaiChatHome>
        ) : (
          <div className="moyai-chat-conversation">
            <div className="moyai-chat-transcript-layout">
              <div ref={messagesScrollRef} className="moyai-chat-transcript" style={{ overflowAnchor: "none" }}>
                <ChatMessages
                  messages={activeConversation!.messages}
                  isStreaming={isStreaming}
                  expandToolCalls={expandToolCalls}
                  onEditMessage={handleEditAndResend}
                />
              </div>
              {showScrollButton && (
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => {
                    const el = messagesScrollRef.current;
                    if (el) {
                      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
                      if (streamScrollLock.current !== null) {
                        streamScrollLock.current = el.scrollHeight;
                      }
                    }
                  }}
                  className="absolute bottom-[100px] left-1/2 -translate-x-1/2 z-chrome rounded-full border bg-background/75 text-muted-foreground shadow-sm backdrop-blur-md hover:bg-background/95"
                  aria-label={t("chat.page.scrollToBottom")}
                >
                  <ChevronDown className="h-3 w-3" />
                </Button>
              )}

              <div className="moyai-chat-composer-wrap">{inputBar(true)}</div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
