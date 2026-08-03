"use client";

import { useTerminology } from "@/contexts/TerminologyContext";
import { CircleX, Mic, MicOff, Send, Volume2 } from "lucide-react";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { getGatewayBaseUrl } from "@/components/networking";
import { isSubmitEnterKey } from "@/utils/keyboardUtils";
import { OPEN_AI_VOICE_SELECT_OPTIONS } from "./chatConstants";

interface RealtimeMessage {
  role: "user" | "assistant" | "system" | "status";
  content: string;
  timestamp: Date;
}

interface RealtimePlaygroundProps {
  accessToken: string;
  selectedModel: string;
  customProxyBaseUrl?: string;
  selectedGuardrails?: string[];
}

const sessionUpdate = (voice: string) =>
  JSON.stringify({
    type: "session.update",
    session: {
      type: "realtime",
      modalities: ["text", "audio"],
      voice,
      input_audio_format: "pcm16",
      output_audio_format: "pcm16",
      input_audio_transcription: { model: "gpt-4o-mini-transcribe" },
      turn_detection: { type: "server_vad" },
    },
  });

const RealtimePlayground: React.FC<RealtimePlaygroundProps> = ({
  accessToken,
  selectedModel,
  customProxyBaseUrl,
  selectedGuardrails,
}) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const [messages, setMessages] = useState<RealtimeMessage[]>([]);
  const [inputText, setInputText] = useState("");
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [selectedVoice, setSelectedVoice] = useState("alloy");
  const wsRef = useRef<WebSocket | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const nextPlayTimeRef = useRef(0);

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, scrollToBottom]);

  const addMessage = useCallback((role: RealtimeMessage["role"], content: string) => {
    setMessages((prev) => [...prev, { role, content, timestamp: new Date() }]);
  }, []);

  const appendAssistantText = useCallback((text: string) => {
    setMessages((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.role === "assistant") {
        return [...prev.slice(0, -1), { ...last, content: last.content + text }];
      }
      return [...prev, { role: "assistant", content: text, timestamp: new Date() }];
    });
  }, []);

  const playAudioChunk = useCallback((base64Audio: string) => {
    const raw = atob(base64Audio);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const pcm16 = new Int16Array(bytes.buffer);
    const float32 = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) float32[i] = pcm16[i] / 32768;

    const ctx = audioContextRef.current;
    if (!ctx) return;

    const buffer = ctx.createBuffer(1, float32.length, 24000);
    buffer.getChannelData(0).set(float32);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const now = ctx.currentTime;
    const startTime = Math.max(now, nextPlayTimeRef.current);
    source.start(startTime);
    nextPlayTimeRef.current = startTime + buffer.duration;
  }, []);

  const connect = useCallback(async () => {
    if (wsRef.current) return;
    if (!selectedModel) {
      addMessage("status", t("playground.chatUi.realtimePlayground.selectModelFirst"));
      return;
    }
    setIsConnecting(true);

    try {
      audioContextRef.current = new AudioContext({ sampleRate: 24000 });

      const baseUrl = customProxyBaseUrl || getGatewayBaseUrl();
      const wsBase = baseUrl.replace(/^http/, "ws");
      let url = `${wsBase}/v1/realtime?model=${encodeURIComponent(selectedModel)}`;
      if (selectedGuardrails && selectedGuardrails.length > 0) {
        url += `&guardrails=${encodeURIComponent(selectedGuardrails.join(","))}`;
      }

      const ws = new WebSocket(url, ["realtime", `openai-insecure-api-key.${accessToken}`]);

      ws.onopen = () => {
        setIsConnected(true);
        setIsConnecting(false);
        addMessage("status", t("playground.chatUi.realtimePlayground.connectedStatus"));
      };

      ws.onmessage = async (event) => {
        try {
          let raw = event.data;
          if (raw instanceof Blob) {
            raw = await raw.text();
          } else if (raw instanceof ArrayBuffer) {
            raw = new TextDecoder().decode(raw);
          }
          const data = JSON.parse(raw);
          const type = data.type;

          if (type === "session.created") {
            ws.send(sessionUpdate(selectedVoice));
          } else if (type === "session.updated") {
            // session configured
          } else if (
            // GA: response.output_audio.delta  |  beta: response.audio.delta
            type === "response.output_audio.delta" ||
            type === "response.audio.delta"
          ) {
            if (data.delta) playAudioChunk(data.delta);
          } else if (
            // GA: response.output_text.delta / response.output_audio_transcript.delta
            // beta: response.text.delta / response.audio_transcript.delta
            type === "response.output_text.delta" ||
            type === "response.output_audio_transcript.delta" ||
            type === "response.audio_transcript.delta" ||
            type === "response.text.delta"
          ) {
            if (data.delta) appendAssistantText(data.delta);
          } else if (type === "conversation.item.input_audio_transcription.completed") {
            if (data.transcript) addMessage("user", data.transcript);
          } else if (type === "response.done") {
            // Ensure we have the full text if deltas were missed.
            // Accept both beta (type=text/audio) and GA (type=output_text/output_audio) content.
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              if (last && last.role === "assistant" && last.content) return prev;
              const output = data.response?.output || [];
              const texts: string[] = [];
              for (const item of output) {
                for (const c of item.content || []) {
                  // beta: c.text (type=text), c.transcript (type=audio)
                  // GA:   c.text (type=output_text), c.transcript (type=output_audio)
                  const t = c.text || c.transcript;
                  if (t) texts.push(t);
                }
              }
              if (texts.length > 0) {
                return [...prev, { role: "assistant" as const, content: texts.join(""), timestamp: new Date() }];
              }
              return prev;
            });
          } else if (type === "error") {
            addMessage(
              "status",
              t("playground.chatUi.realtimePlayground.errorStatus", {
                message: String(data.error?.message || JSON.stringify(data.error)),
              }),
            );
          }
        } catch {
          // ignore parse errors
        }
      };

      ws.onerror = () => {
        addMessage("status", t("playground.chatUi.realtimePlayground.websocketError"));
        setIsConnected(false);
        setIsConnecting(false);
      };

      ws.onclose = () => {
        addMessage("status", t("playground.chatUi.realtimePlayground.disconnectedStatus"));
        setIsConnected(false);
        setIsConnecting(false);
        wsRef.current = null;
      };

      wsRef.current = ws;
    } catch (err: any) {
      addMessage(
        "status",
        t("playground.chatUi.realtimePlayground.connectionFailed", { message: String(err.message) }),
      );
      setIsConnecting(false);
    }
  }, [
    accessToken,
    selectedModel,
    selectedVoice,
    customProxyBaseUrl,
    selectedGuardrails,
    addMessage,
    appendAssistantText,
    playAudioChunk,
    t,
  ]);

  const disconnect = useCallback(() => {
    stopRecording();
    wsRef.current?.close();
    wsRef.current = null;
    audioContextRef.current?.close();
    audioContextRef.current = null;
    nextPlayTimeRef.current = 0;
    configureSessionRef.current = false;
    setIsConnected(false);
  }, []);

  const startRecording = useCallback(async () => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;

    wsRef.current.send(sessionUpdate(selectedVoice));

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const ctx = audioContextRef.current || new AudioContext({ sampleRate: 24000 });
      audioContextRef.current = ctx;

      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;

      processor.onaudioprocess = (e) => {
        if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
        const input = e.inputBuffer.getChannelData(0);

        // Resample to 24kHz if needed
        const sampleRate = ctx.sampleRate;
        const targetRate = 24000;
        let samples: Float32Array;
        if (sampleRate !== targetRate) {
          const ratio = sampleRate / targetRate;
          const newLength = Math.round(input.length / ratio);
          samples = new Float32Array(newLength);
          for (let i = 0; i < newLength; i++) {
            samples[i] = input[Math.round(i * ratio)] || 0;
          }
        } else {
          samples = input;
        }

        // Convert to PCM16
        const pcm16 = new Int16Array(samples.length);
        for (let i = 0; i < samples.length; i++) {
          const s = Math.max(-1, Math.min(1, samples[i]));
          pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }

        // Base64 encode and send
        const bytes = new Uint8Array(pcm16.buffer);
        let binary = "";
        for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
        const b64 = btoa(binary);

        wsRef.current!.send(JSON.stringify({ type: "input_audio_buffer.append", audio: b64 }));
      };

      source.connect(processor);
      processor.connect(ctx.destination);
      setIsRecording(true);
      addMessage("status", t("playground.chatUi.realtimePlayground.listeningStatus"));
    } catch (err: any) {
      addMessage("status", t("playground.chatUi.realtimePlayground.microphoneError", { message: String(err.message) }));
    }
  }, [addMessage, selectedVoice, t]);

  const stopRecording = useCallback(() => {
    processorRef.current?.disconnect();
    processorRef.current = null;
    mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    mediaStreamRef.current = null;
    setIsRecording(false);
  }, []);

  const configureSessionRef = useRef(false);

  const ensureTextSession = useCallback(() => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    if (configureSessionRef.current) return;
    configureSessionRef.current = true;
    wsRef.current.send(sessionUpdate(selectedVoice));
  }, [selectedVoice]);

  const sendTextMessage = useCallback(() => {
    if (!inputText.trim() || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    const text = inputText.trim();
    addMessage("user", text);
    setInputText("");

    wsRef.current.send(
      JSON.stringify({
        type: "conversation.item.create",
        item: {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text }],
        },
      }),
    );
    wsRef.current.send(JSON.stringify({ type: "response.create" }));
  }, [inputText, addMessage, ensureTextSession]);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
      audioContextRef.current?.close();
      mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-border bg-muted">
        <div className="flex items-center gap-3">
          <Volume2 className="size-5 text-info" />
          <span className="font-semibold text-foreground">{t("playground.chatUi.realtimePlayground.title")}</span>
          <span className={`inline-block w-2 h-2 rounded-full ${isConnected ? "bg-success" : "bg-border"}`} />
          <span className="text-xs text-muted-foreground">
            {isConnected
              ? t("playground.chatUi.realtimePlayground.connected")
              : isConnecting
                ? t("playground.chatUi.realtimePlayground.connecting")
                : t("playground.chatUi.realtimePlayground.disconnected")}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Select
            value={selectedVoice}
            onValueChange={(voice) => setSelectedVoice(voice ?? selectedVoice)}
            disabled={isConnected}
          >
            <SelectTrigger size="sm" className="w-[220px]" aria-label={t("playground.chatUi.realtimePlayground.voice")}>
              <SelectValue>
                {OPEN_AI_VOICE_SELECT_OPTIONS.filter((v) => v.value === selectedVoice).map((v) => t(v.label))}
              </SelectValue>
            </SelectTrigger>
            <SelectContent>
              {OPEN_AI_VOICE_SELECT_OPTIONS.map((voice) => (
                <SelectItem key={voice.value} value={voice.value}>
                  {t(voice.label)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {!isConnected ? (
            <Button onClick={connect} disabled={isConnecting} size="sm">
              {t("playground.chatUi.realtimePlayground.connect")}
            </Button>
          ) : (
            <Button variant="destructive" onClick={disconnect} size="sm">
              <CircleX />
              {t("playground.chatUi.realtimePlayground.disconnect")}
            </Button>
          )}
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {messages.length === 0 && !isConnected && (
          <div className="flex flex-col items-center justify-center h-full text-muted-foreground gap-3">
            <Volume2 className="size-12" />
            <span className="text-lg text-muted-foreground">
              {t("playground.chatUi.realtimePlayground.emptyTitle")}
            </span>
            <p className="text-sm text-muted-foreground text-center max-w-md">
              <Trans i18nKey="playground.chatUi.realtimePlayground.emptyIntro" components={{ action: <b /> }} />{" "}
              {term(t("playground.chatUi.realtimePlayground.emptyResponds"))}
            </p>
          </div>
        )}
        {messages.map((msg, i) => (
          <div
            key={i}
            className={`flex ${msg.role === "user" ? "justify-end" : msg.role === "status" ? "justify-center" : "justify-start"}`}
          >
            {msg.role === "status" ? (
              <div className="text-xs text-muted-foreground italic px-3 py-1">{msg.content}</div>
            ) : (
              <div
                className={`max-w-[75%] rounded-2xl px-4 py-2.5 ${
                  msg.role === "user"
                    ? "bg-info text-info-foreground rounded-br-md"
                    : "bg-muted text-foreground rounded-bl-md"
                }`}
              >
                <div className="text-xs font-medium mb-0.5 opacity-70">
                  {msg.role === "user"
                    ? t("playground.chatUi.realtimePlayground.you")
                    : term(t("playground.chatUi.realtimePlayground.ai"))}
                </div>
                <div className="text-sm whitespace-pre-wrap">{msg.content}</div>
              </div>
            )}
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>

      {/* Input area */}
      {isConnected && (
        <div className="border-t border-border p-3 bg-card">
          <div className="flex items-center gap-2">
            <Button
              size="icon-lg"
              variant={isRecording ? "destructive" : "outline"}
              onClick={isRecording ? stopRecording : startRecording}
              title={
                isRecording
                  ? t("playground.chatUi.realtimePlayground.stopRecording")
                  : t("playground.chatUi.realtimePlayground.startRecording")
              }
              className={`rounded-full ${isRecording ? "animate-pulse" : ""}`}
            >
              {isRecording ? <MicOff /> : <Mic />}
            </Button>
            <Input
              placeholder={t("playground.chatUi.realtimePlayground.inputPlaceholder")}
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (isSubmitEnterKey(e)) {
                  sendTextMessage();
                }
              }}
              className="h-10 flex-1"
            />
            <Button
              size="icon-lg"
              onClick={sendTextMessage}
              disabled={!inputText.trim()}
              aria-label={t("playground.chatUi.realtimePlayground.send")}
            >
              <Send />
            </Button>
          </div>
          {isRecording && (
            <div className="mt-2 flex items-center gap-2 text-destructive text-xs">
              <span className="inline-block w-2 h-2 rounded-full bg-destructive animate-pulse" />
              {t("playground.chatUi.realtimePlayground.listeningHint")}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default RealtimePlayground;
