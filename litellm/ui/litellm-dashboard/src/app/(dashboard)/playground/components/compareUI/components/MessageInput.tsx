import { useRef, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { ArrowUp } from "lucide-react";
import { useTranslation } from "react-i18next";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupTextarea } from "@/components/ui/input-group";

interface MessageInputProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  disabled?: boolean;
  hasAttachment?: boolean;
  attachments?: ReactNode;
  uploadComponent?: ReactNode;
}

export function MessageInput({
  value,
  onChange,
  onSend,
  disabled,
  hasAttachment,
  attachments,
  uploadComponent,
}: MessageInputProps) {
  const { t } = useTranslation();
  const message = useRef<HTMLTextAreaElement>(null);
  const canSend = !disabled && (value.trim().length > 0 || Boolean(hasAttachment));

  const focusMessage = (event: MouseEvent<HTMLDivElement>) => {
    if ((event.target as HTMLElement).closest("button, input")) return;
    message.current?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    event.preventDefault();
    if (canSend) onSend();
  };

  return (
    <InputGroup>
      {attachments && (
        <InputGroupAddon align="block-start" onClick={focusMessage}>
          {attachments}
        </InputGroupAddon>
      )}
      <InputGroupTextarea
        ref={message}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={t("playground.compare.input.placeholder")}
        aria-label={t("playground.chat.composer.message")}
        disabled={disabled}
        rows={2}
        className="max-h-24"
      />
      <InputGroupAddon align="block-end" onClick={focusMessage}>
        <span className="ml-auto flex items-center gap-1">
          {uploadComponent}
          <InputGroupButton
            size="icon-xs"
            variant="default"
            aria-label={t("playground.compare.input.send")}
            disabled={!canSend}
            onClick={onSend}
          >
            <ArrowUp />
          </InputGroupButton>
        </span>
      </InputGroupAddon>
    </InputGroup>
  );
}
